#pragma once

#ifndef __METAL_VERSION__
#include <lucent/scene/gpu_types.h>
#endif

// One algebra for the CPU reference, MSL and CUDA. RealBall/Sturm checks of the
// elimination and radiance measure live in kb/toolkit/verify_m06_symrs.py.
#ifdef __METAL_VERSION__
namespace m06 {
using Real = float;
using V = float3;
#define M06_REF thread
constant constexpr Real tolerance = 2e-5f;
constant constexpr Real roundoff = 2.4e-7f;
#else
#include <algorithm>
#include <cmath>
namespace lucent::m06 {
#define M06_REF
using std::max;
using std::min;
#if defined(__CUDACC__) || defined(LUCENT_CUDA_SYNTAX_CHECK)
using Real = float;
using V = ::float3;
inline constexpr Real tolerance = 2e-5f;
inline constexpr Real roundoff = 2.4e-7f;
LU_HD inline Real abs(Real a) { return fabsf(a); }
LU_HD inline Real sqrt(Real a) { return sqrtf(a); }
LU_HD inline Real fma(Real a, Real b, Real c) { return fmaf(a, b, c); }
LU_HD inline V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
LU_HD inline V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
LU_HD inline V operator*(V v, Real a) { return {v.x * a, v.y * a, v.z * a}; }
#else
using Real = double;
using std::abs;
using std::fma;
using std::sqrt;
inline constexpr Real tolerance = 2e-12;
inline constexpr Real roundoff = 2e-15;
struct V {
    Real x, y, z;
    LU_HD V operator+(V v) const { return {x + v.x, y + v.y, z + v.z}; }
    LU_HD V operator-(V v) const { return {x - v.x, y - v.y, z - v.z}; }
    LU_HD V operator*(Real a) const { return {x * a, y * a, z * a}; }
};
#endif
LU_HD inline Real dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
LU_HD inline V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
#endif

LU_HD inline Real norm(V v) { return sqrt(dot(v, v)); }
LU_HD inline Real det(V a, V b, V c) { return dot(cross(a, b), c); }

// Distance to the double cone in the axial plane is max(0, |h x axis| cos(alpha)
// - |h . axis| sin(alpha)). Square only after moving the nonnegative terms to the right.
LU_HD inline bool overlaps(V h, V axis, Real spread, Real error) {
    V perpendicular = cross(h, axis);
    Real limit = abs(dot(h, axis)) * spread + error;
    return dot(perpendicular, perpendicular) * (Real(1) - spread * spread) <= limit * limit * (Real(1) + 2 * roundoff);
}

struct ConeQuery {
    V light, ld_ior, ld_inv;
    Real scale, slack, min_cos;
};
LU_HD inline ConeQuery cone_query(V light, Real scale, Real ior) {
    Real inv = Real(1) / ior;
    return {light, light * ior, light * inv, scale, Real(2e-5f) * (Real(1) + max(ior, inv)), min(ior, inv)};
}

// Transform to caster local space without normalizing the interpolant.
// The ray directions from a ball of radius rho subtend at most asin(rho/r).
LU_HD inline bool candidate(V local_w, M06_REF const ConeQuery& q, V axis, Real spread, Real rho, Real distance,
                            Real world_cos = 1) {
    if (distance <= rho || spread >= 1) return true;
    Real sine = rho / distance;
    Real chord = sine * sqrt(Real(2) / (Real(1) + sqrt(max(Real(0), Real(1) - sine * sine))));
    Real error = q.scale * (chord + q.slack);
    if (overlaps(local_w - q.light, axis, spread, error)) return true;
    // Transmission requires w and D on the same side of n || w - eta D. Below
    // min(eta,1/eta) their two projections have opposite signs for either IOR.
    if (world_cos + chord + q.slack < q.min_cos) return false;
    return overlaps(local_w - q.ld_ior, axis, spread, error) || overlaps(local_w - q.ld_inv, axis, spread, error);
}

#ifndef __METAL_VERSION__
LU_HD inline bool candidate(V local_w, V local_light, V axis, Real spread, Real rho, Real distance, Real scale,
                            Real ior) {
    return candidate(local_w, cone_query(local_light, scale, ior), axis, spread, rho, distance);
}
#endif

LU_HD inline bool owns(unsigned mask, Real u, Real v) {
    if (u == 0 && v == 0) return (mask & 8u) != 0;
    if (u == 1) return (mask & 16u) != 0;
    if (v == 1) return (mask & 32u) != 0;
    if (u + v == 1) return (mask & 1u) != 0;
    if (u == 0) return (mask & 2u) != 0;
    if (v == 0) return (mask & 4u) != 0;
    return true;
}

struct Patch {
    V p, e, f, n, nu, nv;
}; // p=a-x, raw (not individually normalized) normals
struct Root {
    Real u, v, g;
};
struct Solutions {
    Root roots[6];
    int count;
};
struct Polynomial {
    Real c[7];
}; // ascending powers
struct Zeros {
    Real t[6];
    int count;
};

// At a regular root cross(d - eta |d| D, n) vanishes. For barycentric weights b,
// interpolate q_i = d_i - eta |d_i| D and n_i. The cross of these interpolants
// differs from the interpolated corner residual by the sum of pairwise cross
// terms weighted by b_i b_j. Their weights sum to at most 1/3.
LU_HD inline bool separates(Real a, Real b, Real c, Real ab, Real ac, Real bc, Real error) {
    Real gap = max(min(a, min(b, c)), -max(a, max(b, c)));
    return gap > max(abs(ab), max(abs(ac), abs(bc))) / 3 + error;
}

LU_HD inline bool root_possible(M06_REF const Patch& t, V D, Real eta) {
    V a = t.p, b = a + t.e, c = a + t.f;
    Real ra = norm(a), rb = norm(b), rc = norm(c);
    Real rmin = min(ra, min(rb, rc)), rmax = max(ra, max(rb, rc));
    if (!(rmin > 0)) return true;
    V qa = a - D * (eta * ra), qb = b - D * (eta * rb), qc = c - D * (eta * rc);
    V na = t.n, nb = na + t.nu, nc = na + t.nv;
    V ha = cross(qa, na), hb = cross(qb, nb), hc = cross(qc, nc);
    V ab = cross(qb - qa, t.nu), ac = cross(qc - qa, t.nv), bc = cross(qb - qc, t.nu - t.nv);
    // For r_bar = sum b_i |d_i|, r_bar² - |d|² <= sum_{i<j} b_i b_j |d_i-d_j|².
    // Divide by r_bar + |d| >= rmin and include the unsquared acceptance tolerance.
    V edge = t.e - t.f;
    Real width2 = max(dot(t.e, t.e), max(dot(t.f, t.f), dot(edge, edge)));
    Real slack = (tolerance + 32 * roundoff * (1 + eta)) * rmax;
    Real error = sqrt(max(dot(na, na), max(dot(nb, nb), dot(nc, nc)))) * (eta * width2 / (3 * rmin) + slack);
    return !separates(ha.x, hb.x, hc.x, ab.x, ac.x, bc.x, error) &&
           !separates(ha.y, hb.y, hc.y, ab.y, ac.y, bc.y, error) &&
           !separates(ha.z, hb.z, hc.z, ab.z, ac.z, bc.z, error);
}

LU_HD inline Real eval(M06_REF const Polynomial& p, int degree, Real t) {
    Real f = p.c[degree];
    for (int i = degree - 1; i >= 0; --i)
        f = f * t + p.c[i];
    return f;
}

// Stable q-form for the base case and the quadratic Cramer denominator.
LU_HD inline Zeros quadratic(Real a, Real b, Real c, Real lo, Real hi) {
    Zeros roots = {};
    if (a == 0) {
        if (b != 0) {
            Real z = -c / b;
            if (z >= lo && z <= hi) roots.t[roots.count++] = z;
        }
        return roots;
    }
    Real ac = 4 * a * c;
    Real disc = fma(b, b, -ac) - fma(4 * a, c, -ac);
    if (disc < 0) return roots;
    Real q = (b >= 0 ? -b - sqrt(disc) : -b + sqrt(disc)) * Real(0.5);
    Real x = q / a, y = (q == 0 || disc == 0) ? x : c / q;
    if (min(x, y) >= lo && min(x, y) <= hi) roots.t[roots.count++] = min(x, y);
    if (x != y && max(x, y) >= lo && max(x, y) <= hi) roots.t[roots.count++] = max(x, y);
    return roots;
}

// Rolle isolation: zeros of the next derivative partition the interval into
// monotone pieces. Bisect sign changes to adjacent representable numbers.
// A shared critical endpoint is owned once; no Newton seed probabilities.
LU_HD inline Zeros isolate(M06_REF const Polynomial& p, int degree, Real lo, Real hi) {
    while (degree > 0 && p.c[degree] == 0)
        --degree;
    Zeros prev = {};
    for (int order = max(0, degree - 2); order >= 0; --order) {
        Polynomial q = {};
        int d = degree - order;
        for (int i = 0; i <= d; ++i) {
            Real c = p.c[i + order];
            for (int j = 1; j <= order; ++j)
                c *= Real(i + j);
            q.c[i] = c;
        }
        if (d <= 2) {
            prev = quadratic(q.c[2], q.c[1], q.c[0], lo, hi);
            continue;
        }
        Zeros next = {};
        Real a = lo, fa = eval(q, d, a);
        if (fa == 0) next.t[next.count++] = a;
        for (int i = 0; i <= prev.count && next.count < d; ++i) {
            Real b = i < prev.count ? prev.t[i] : hi;
            Real fb = eval(q, d, b);
            if (fb == 0 && b > a) {
                next.t[next.count++] = b;
            } else if (fa != 0 && fb != 0 && (fa < 0) != (fb < 0)) {
                Real l = a, r = b;
                while (true) {
                    Real mid = l * Real(0.5) + r * Real(0.5);
                    if (!(mid > l && mid < r)) break;
                    // Zero-padded coefficients give Metal fixed offsets in the hot Horner loop.
                    Real f = eval(q, 6, mid);
                    if (f == 0) {
                        l = mid;
                        r = mid;
                        break;
                    }
                    if ((fa < 0) == (f < 0))
                        l = mid;
                    else
                        r = mid;
                }
                next.t[next.count++] = abs(eval(q, d, l)) < abs(eval(q, d, r)) ? l : r;
            }
            a = b;
            fa = fb;
        }
        prev = next;
    }
    return prev;
}

// P04: unnormalized pinhole directions are f + dx*i + dy*j, in pixel units.
// f can be any raster origin for the Jacobian; use the pixel center for splats.
struct Film {
    V eye, f, dx, dy;
};

// Joint sheet density per triangle is 2 (one uniform barycentric draw).
// Return 2 J_C times the unit receiver normal, not a directional PDF.
LU_HD inline V pixel_area(Film film, V x, V h) {
    V q = x - film.eye;
    Real z = det(q, film.dx, film.dy) / det(film.f, film.dx, film.dy);
    return h * (2 * abs(det(q, film.dx, film.dy) / dot(h, q)) * z * z);
}

// A pixel that straddles the horizon has no finite corner enclosure. Disable
// pruning in that case, never the proposal. Otherwise the quad is convex.
LU_HD inline bool pixel_bounds(Film film, V plane, V h, M06_REF V& center, M06_REF Real& radius) {
    Real height = dot(h, plane - film.eye);
    if (height == 0) return false;
    center = plane;
    radius = -1;
    V corners[4];
    int count = 0;
    for (int i = 0; i < 4; ++i) {
        V p = film.f + film.dx * ((i & 1) ? Real(0.5) : Real(-0.5)) + film.dy * ((i & 2) ? Real(0.5) : Real(-0.5));
        Real den = dot(h, p);
        if (height * den > 0) corners[count++] = film.eye + p * (height / den);
    }
    if (count != 4) return count != 0;
    center = (corners[0] + corners[1] + corners[2] + corners[3]) * Real(0.25);
    for (int i = 0; i < 4; ++i)
        radius = max(radius, norm(corners[i] - center));
    return true;
}

// G_rad = A/B, J_X = B/H, K = A/H. Power MIS evaluates the two finite
// gains directly; normalize before squaring (the minors carry area units).
LU_HD inline Real gain(V ng, V n, V D, V w, Real jac, V area, bool sheet) {
    Real a = abs(dot(w, ng) * dot(D, n)), b = abs(jac), c = abs(dot(area, w) * dot(w, n));
    if (c == 0) return sheet ? 0 : a / b;
    Real scale = max(b, c);
    b /= scale;
    c /= scale;
    return (a / scale) * (sheet ? c : b) / (b * b + c * c);
}

struct Splat {
    V x, w;
    Real r, g;
};

// Inverse Snell and exact plane intersection. Here t.p is the world vertex
// (not receiver-relative). Test the half-open pixel, not a blurred footprint.
LU_HD inline Splat splat(M06_REF const Patch& t, V D, Real eta, Real u, Real v, Film film, V plane, V h) {
    V y = t.p + t.e * u + t.f * v, n = t.n + t.nu * u + t.nv * v;
    Real nn = dot(n, n), nd = dot(n, D);
    if (!(eta > 0 && eta < 1 && nn > 0 && nd != 0)) return {};
    Real g = sqrt((1 - eta * eta) * nn + eta * eta * nd * nd);
    Real k = ((nd > 0 ? g : -g) - eta * nd) / nn;
    V w = D * eta + n * k, ng = cross(t.e, t.f);
    if (!(dot(w, ng) * dot(D, ng) > 0) || dot(h, w) == 0) return {};
    Real r = dot(h, y - plane) / dot(h, w);
    if (!(r > 0)) return {};
    V x = y - w * r, q = x - film.eye;
    Real z = det(q, film.dx, film.dy);
    if (!(z * det(film.f, film.dx, film.dy) > 0)) return {};
    Real i = det(film.f, q, film.dy) / z, j = det(film.f, film.dx, q) / z;
    if (!(i >= Real(-0.5) && i < Real(0.5) && j >= Real(-0.5) && j < Real(0.5))) return {};
    V a = t.e - t.nu * (r * k) - D * (eta * dot(w, t.e));
    V b = t.f - t.nv * (r * k) - D * (eta * dot(w, t.f));
    return {x, w, r, gain(ng, n, D, w, det(a, b, n), pixel_area(film, x, h), true)};
}

// dr=(delta.d(delta))/r. Eliminate dr from M: |det M| = r |det(A,B,N)|.
// Polish in the original unsquared chart, including when Cramer is ill conditioned.
LU_HD inline void accept(M06_REF Solutions& out, M06_REF const Patch& t, V D, Real eta, bool reflection, Real u, Real v,
                         Real s, V area_pdf) {
    for (int step = 0; step <= 3; ++step) {
        V d = t.p + t.e * u + t.f * v, n = t.n + t.nu * u + t.nv * v;
        Real r = norm(d);
        if (!(r > 0)) return;
        V w = d * (Real(1) / r);
        V a = t.e + t.nu * s - D * (eta * dot(w, t.e)), b = t.f + t.nv * s - D * (eta * dot(w, t.f));
        Real jac = det(a, b, n);
        if (jac == 0) return; // non-regular chart, never clamp a finite weight
        V err = D * (eta * r) - d - n * s;
        if (step == 3 || norm(err) <= 2 * roundoff * r) {
            if (!(u >= 0 && v >= 0 && u + v <= 1 && norm(err) <= tolerance * r)) return;
            Real side = reflection ? Real(-1) : Real(1);
            V ng = cross(t.e, t.f);
            if (!(side * dot(w, n) * dot(D, n) > 0 && side * dot(w, ng) * dot(D, ng) > 0)) return;
            Real g = gain(ng, n, D, w, jac, area_pdf, false);
            if (g > 0 && out.count < 6) out.roots[out.count++] = {u, v, g};
            return;
        }
        u += det(err, b, n) / jac;
        v += det(a, err, n) / jac;
        s += det(a, b, err) / jac;
    }
}

// At Delta=0 a compatible rank-two linear system leaves a line. Intersect
// that line with |delta|^2=r^2 rather than dividing by zero or losing both roots.
LU_HD inline bool singular(M06_REF Solutions& out, M06_REF const Patch& t, V D, Real eta, bool reflection, Real s,
                           V area_pdf) {
    V a = t.e + t.nu * s, b = t.f + t.nv * s, c = D * (-eta), rhs = t.p * Real(-1) - t.n * s;
    bool swap_uv = norm(cross(a, c)) < norm(cross(b, c));
    V base = swap_uv ? b : a, free_col = swap_uv ? a : b;
    V normal = cross(base, c);
    Real den = dot(normal, normal);
    if (!(den > 0) || abs(dot(normal, rhs)) > roundoff * sqrt(den) * (norm(a) + norm(b))) return false;
    Real u0 = det(rhs, c, normal) / den, du = -det(free_col, c, normal) / den;
    Real r0 = det(base, rhs, normal) / den, dr = -det(base, free_col, normal) / den;
    V e = swap_uv ? t.f : t.e, f = swap_uv ? t.e : t.f;
    V p = t.p + e * u0, q = f + e * du;
    Polynomial quadratic = {{dot(p, p) - r0 * r0, 2 * (dot(p, q) - r0 * dr), dot(q, q) - dr * dr}};
    Zeros roots = isolate(quadratic, 2, 0, 1);
    for (int i = 0; i < roots.count; ++i) {
        Real v = roots.t[i], u = u0 + du * v;
        if (r0 + dr * v > 0) accept(out, t, D, eta, reflection, swap_uv ? v : u, swap_uv ? u : v, s, area_pdf);
    }
    return true;
}

LU_HD inline void deflate(M06_REF Polynomial& p, int degree, Real root) {
    Real a = p.c[degree];
    p.c[degree] = 0;
    for (int i = degree - 1; i >= 0; --i) {
        Real b = p.c[i];
        p.c[i] = a;
        a = b + root * a;
    }
}

LU_HD inline Real cauchy(M06_REF const Polynomial& p, int degree) {
    while (degree > 0 && p.c[degree] == 0)
        --degree;
    Real b = 0;
    for (int i = 0; i < degree; ++i)
        b = max(b, abs(p.c[i] / p.c[degree]));
    return Real(1) + b;
}

// Roundoff in the two constant terms controls whether roots straddle a
// near-tangent extremum. Retain the low part of each product and sum.
LU_HD inline Real sum_error(Real a, Real b, Real sum) {
#ifdef __clang__
#pragma clang fp reassociate(off)
#endif
    Real z = sum - a;
    return (a - (sum - z)) + (b - z);
}
LU_HD inline Real offset_component(Real a, Real b, Real c, Real d, Real e) {
    Real p = c * d, sum = p + e;
    return fma(a, b, sum) + (fma(c, d, -p) + sum_error(p, e, sum));
}
LU_HD inline Real length_error(V p, Real eta, Real q0) {
    Real xx = p.x * p.x, yy = p.y * p.y, zz = p.z * p.z, xy = xx + yy, r2 = xy + zz;
    Real error =
        fma(p.x, p.x, -xx) + fma(p.y, p.y, -yy) + fma(p.z, p.z, -zz) + sum_error(xx, yy, xy) + sum_error(xy, zz, r2);
    Real eta2 = eta * eta, q2 = q0 * q0;
    return fma(eta2, r2, -q2) + (eta2 * error + r2 * fma(eta, eta, -eta2) - fma(q0, q0, -q2));
}

LU_HD inline Solutions solve(M06_REF const Patch& t, V D, Real eta, bool reflection = false, V area_pdf = V{0, 0, 0}) {
    Solutions out = {};
    V n = t.n + (t.nu + t.nv) * (Real(1) / 3), center = t.p + (t.e + t.f) * (Real(1) / 3);
    // Expand about the central multiplier so nearby physical roots do not
    // subtract world-scale, nearly equal coefficients at a focus.
    Real shift = dot(n, n) > 0 ? dot(D * (eta * norm(center)) - center, n) / dot(n, n) : 0;
    // Shift both unknowns: t = s - shift and q = eta*r - q0.
    Real q0 = eta * norm(t.p);
    V a = t.e + t.nu * shift, b = t.f + t.nv * shift, c = D * Real(-1);
    V rhs = {offset_component(D.x, q0, -shift, t.n.x, -t.p.x), offset_component(D.y, q0, -shift, t.n.y, -t.p.y),
             offset_component(D.z, q0, -shift, t.n.z, -t.p.z)};
    V area[3] = {cross(a, b), cross(t.nu, b) + cross(a, t.nv), cross(t.nu, t.nv)};
    Polynomial d = {}, pu = {}, pv = {}, pr = {};
    pu.c[0] = det(rhs, b, c);
    pu.c[1] = det(rhs, t.nv, c) - det(t.n, b, c);
    pu.c[2] = -det(t.n, t.nv, c);
    pv.c[0] = det(a, rhs, c);
    pv.c[1] = det(t.nu, rhs, c) - det(a, t.n, c);
    pv.c[2] = -det(t.nu, t.n, c);
    for (int i = 0; i < 3; ++i) {
        d.c[i] = dot(area[i], c);
        pr.c[i] += dot(area[i], rhs);
        pr.c[i + 1] -= dot(area[i], t.n);
    }
    Real min_n = min(dot(n, t.n), min(dot(n, t.n + t.nu), dot(n, t.n + t.nv)));
    Real max_r = max(norm(t.p), max(norm(t.p + t.e), norm(t.p + t.f)));
    // |s N| <= (1+eta) r. If normals span a hemisphere, fall back to
    // the Cauchy root bound for each polynomial instead.
    Real bound = min_n > 0 ? (Real(1) + eta) * max_r * norm(n) / min_n : 0;
    bool rank_two = d.c[0] == 0 && d.c[1] == 0 && d.c[2] == 0;
    Polynomial compat = d;
    if (rank_two) compat = (pu.c[0] != 0 || pu.c[1] != 0 || pu.c[2] != 0) ? pu : pv;
    Real db = bound > 0 ? bound : cauchy(compat, 2) + abs(shift);
    Zeros poles = isolate(compat, 2, -db - shift, db - shift);
    int degree = 2;
    for (int i = 0; i < poles.count; ++i) {
        Real z = poles.t[i];
        if (singular(out, t, D, eta, reflection, z + shift, area_pdf) && !rank_two) {
            deflate(d, degree, z);
            deflate(pu, degree, z);
            deflate(pv, degree, z);
            deflate(pr, degree + 1, z);
            --degree;
        }
    }
    if (rank_two) return out;
    Polynomial poly = {};
    // pr/d = eta*r - q0. Expand eta² |delta|² - (q0 + pr/d)²
    // locally rather than subtracting two receiver-distance squares.
    Real k = length_error(t.p, eta, q0);
    for (int i = 0; i <= degree; ++i) {
        V y = t.e * pu.c[i] + t.f * pv.c[i];
        Real h = k * d.c[i] + 2 * eta * eta * dot(t.p, y);
        for (int j = 0; j <= degree; ++j)
            poly.c[i + j] += h * d.c[j] + eta * eta * dot(y, t.e * pu.c[j] + t.f * pv.c[j]);
        for (int j = 0; j <= degree + 1; ++j)
            poly.c[i + j] -= 2 * q0 * d.c[i] * pr.c[j];
    }
    for (int i = 0; i <= degree + 1; ++i)
        for (int j = 0; j <= degree + 1; ++j)
            poly.c[i + j] -= pr.c[i] * pr.c[j];
    if (bound == 0) bound = cauchy(poly, 2 * degree + 2) + abs(shift);
    Zeros roots = isolate(poly, 2 * degree + 2, -bound - shift, bound - shift);
    for (int i = 0; i < roots.count; ++i) {
        Real z = roots.t[i], den = eval(d, degree, z);
        if (den == 0 || !(eval(pr, degree + 1, z) / den + q0 > 0)) continue;
        accept(out, t, D, eta, reflection, eval(pu, degree, z) / den, eval(pv, degree, z) / den, z + shift, area_pdf);
    }
    return out;
}
#undef M06_REF
} // namespace m06
