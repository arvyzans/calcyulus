// Calcyulus as a local browser app (C++17). Keep httplib.h and json.hpp beside this file.
// Mac/Linux: c++ -std=c++17 physics_app.cpp -o physics_app -pthread && ./physics_app
// Windows (MinGW): g++ -std=c++17 physics_app.cpp -o physics_app.exe -lws2_32
#include "httplib.h"
#include "json.hpp"
#include <array>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <map>
#include <sstream>

using json = nlohmann::json;
using V = std::vector<std::string>;
const double G = 10.0, PI = std::acos(-1.0);

struct Calc { std::string group, name; V fields; std::function<std::string(const V&)> run; };

void fail(const std::string& m) { throw std::runtime_error(m); }
std::string trim(const std::string& s) {
    auto a = s.find_first_not_of(" \t\r\n\""), b = s.find_last_not_of(" \t\r\n\"");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}
double num(const std::string& s) {
    std::string t = trim(s);
    char* end = nullptr;
    double v = std::strtod(t.c_str(), &end);
    if (t.empty() || *end || !std::isfinite(v)) fail("Not a number: \"" + s + "\" (use a dot for decimals)");
    return v;
}
double positive(const std::string& s) { double v = num(s); if (v < 0) fail("Value cannot be negative"); return v; }
std::string out(std::initializer_list<std::pair<const char*, double>> rows) {
    std::ostringstream o; o.precision(6);
    for (auto& r : rows) o << r.first << " = " << r.second << "\n";
    return o.str();
}
V split(const std::string& s, char d) {
    V r; std::stringstream ss(s); std::string p;
    while (std::getline(ss, p, d)) r.push_back(trim(p));
    return r;
}

// Reads the chosen columns (1-based) from pasted CSV; rows with a blank chosen cell are skipped.
std::vector<std::vector<double>> table(const std::string& csv, const V& picks) {
    std::stringstream ss(csv); std::string line;
    if (!std::getline(ss, line)) fail("Paste or open a CSV first");
    char d = line.find(';') != std::string::npos ? ';' : line.find('\t') != std::string::npos ? '\t' : ',';
    size_t width = split(line, d).size();
    std::vector<size_t> idx;
    for (auto& p : picks) {
        double c = num(p);
        if (c < 1 || c > width || c != std::floor(c)) fail("Column " + p + " does not exist");
        idx.push_back(static_cast<size_t>(c) - 1);
    }
    std::vector<std::vector<double>> cols(idx.size());
    while (std::getline(ss, line)) {
        V cell = split(line, d);
        bool full = true;
        for (auto i : idx) full = full && i < cell.size() && !cell[i].empty();
        if (!full) continue;
        for (size_t k = 0; k < idx.size(); ++k) cols[k].push_back(num(cell[idx[k]]));
    }
    if (cols.empty() || cols[0].size() < 2) fail("Need at least 2 complete rows");
    return cols;
}
double mean(const std::vector<double>& x) { double s = 0; for (double v : x) s += v; return s / x.size(); }
double cov(const std::vector<double>& x, const std::vector<double>& y) {
    double mx = mean(x), my = mean(y), s = 0;
    for (size_t i = 0; i < x.size(); ++i) s += (x[i] - mx) * (y[i] - my);
    return s / (x.size() - 1);
}

// p-values: regularized incomplete beta and upper gamma functions.
double betacf(double a, double b, double x) {
    double c = 1, d = 1 - (a + b) * x / (a + 1);
    d = 1 / (std::fabs(d) < 1e-30 ? 1e-30 : d);
    double h = d;
    for (int m = 1; m <= 300; ++m) {
        for (double aa : {m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                          -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))}) {
            d = 1 + aa * d; if (std::fabs(d) < 1e-30) d = 1e-30;
            c = 1 + aa / c; if (std::fabs(c) < 1e-30) c = 1e-30;
            d = 1 / d; h *= d * c;
        }
    }
    return h;
}
double ibeta(double a, double b, double x) {
    if (x <= 0) return 0;
    if (x >= 1) return 1;
    double f = std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) + a * std::log(x) + b * std::log(1 - x));
    return x < (a + 1) / (a + b + 2) ? f * betacf(a, b, x) / a : 1 - f * betacf(b, a, 1 - x) / b;
}
double chiP(double x, double df) {
    double a = df / 2, z = x / 2;
    if (z <= 0) return 1;
    double f = std::exp(-z + a * std::log(z) - std::lgamma(a));
    if (z < a + 1) {
        double term = 1 / a, sum = term;
        for (int n = 1; n < 1000; ++n) { term *= z / (a + n); sum += term; }
        return 1 - f * sum;
    }
    double b = z + 1 - a, c = 1e30, d = 1 / b, h = d;
    for (int i = 1; i < 500; ++i) {
        double an = -i * (i - a); b += 2;
        d = an * d + b; if (std::fabs(d) < 1e-30) d = 1e-30;
        c = b + an / c; if (std::fabs(c) < 1e-30) c = 1e-30;
        d = 1 / d; h *= d * c;
    }
    return f * h;
}
std::map<double, std::vector<double>> groups(const V& a) {
    auto c = table(a[0], {a[1], a[2]});
    std::map<double, std::vector<double>> g;
    for (size_t i = 0; i < c[0].size(); ++i) g[c[1][i]].push_back(c[0][i]);
    return g;
}

using Vec = std::array<double, 3>;
Vec vec(const std::string& s) {
    V p = split(s, ',');
    if (p.size() != 3) fail("Enter x,y,z (2D: z = 0)");
    return {num(p[0]), num(p[1]), num(p[2])};
}
double dot3(const Vec& a, const Vec& b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
double len(const Vec& a) { return std::sqrt(dot3(a, a)); }
Vec cross(const Vec& a, const Vec& b) { return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]}; }
double deg(double c) { return std::acos(std::fmax(-1.0, std::fmin(1.0, c))) * 180 / PI; }

Calc units(const std::string& name, std::map<std::string, double> f) {
    std::string list;
    for (auto& u : f) list += (list.empty() ? "" : ", ") + u.first;
    return {"Unit converter", name, {"Value", "From (" + list + ")", "To"}, [f](const V& a) {
        auto x = f.find(trim(a[1])), y = f.find(trim(a[2]));
        if (x == f.end() || y == f.end()) fail("Unknown unit");
        return out({{"Result", num(a[0]) * x->second / y->second}});
    }};
}

// ---------- SPSS-style helpers ----------
using Data = std::vector<double>;
std::string row(const std::string& k, double v) { return out({{k.c_str(), v}}); }
double tP(double t, double df) { return ibeta(df / 2, 0.5, df / (df + t * t)); }
double fP(double F, double d1, double d2) { return ibeta(d2 / 2, d1 / 2, d2 / (d2 + d1 * F)); }
double zP(double z) { return std::erfc(std::fabs(z) / std::sqrt(2.0)); }
// Average ranks for ties; ties receives the sum of (t^3 - t).
Data ranks(const Data& x, double& ties) {
    std::vector<std::pair<double, size_t>> s;
    for (size_t i = 0; i < x.size(); ++i) s.push_back({x[i], i});
    std::sort(s.begin(), s.end());
    Data r(x.size()); ties = 0;
    for (size_t i = 0, j = 0; i < s.size(); i = j) {
        while (j < s.size() && s[j].first == s[i].first) ++j;
        double t = j - i; ties += t * t * t - t;
        for (size_t k = i; k < j; ++k) r[s[k].second] = (i + j + 1) / 2.0;
    }
    return r;
}
// SPSS default percentile (weighted average at (n+1)p); x must be sorted.
double percentile(const Data& x, double p) {
    double h = (x.size() + 1) * p;
    if (h <= 1) return x.front();
    if (h >= x.size()) return x.back();
    size_t i = static_cast<size_t>(h);
    return x[i - 1] + (h - i) * (x[i] - x[i - 1]);
}
double normInv(double p) {
    double lo = -10, hi = 10;
    for (int i = 0; i < 100; ++i) { double m = (lo + hi) / 2; (0.5 * std::erfc(-m / std::sqrt(2.0)) < p ? lo : hi) = m; }
    return lo;
}
// Shapiro-Wilk (Royston 1995).
std::string shapiro(Data x) {
    std::sort(x.begin(), x.end());
    int n = x.size();
    if (n < 3 || n > 5000) fail("Shapiro-Wilk needs 3 to 5000 rows");
    if (x.front() == x.back()) fail("A column has no variation");
    Data m(n), a(n); double mm = 0;
    for (int i = 0; i < n; ++i) { m[i] = normInv((i + 1 - 0.375) / (n + 0.25)); mm += m[i] * m[i]; }
    double u = 1 / std::sqrt(double(n));
    if (n == 3) { a = {-std::sqrt(0.5), 0, std::sqrt(0.5)}; }
    else {
        double an = m[n-1] / std::sqrt(mm) + u * (0.221157 + u * (-0.147981 + u * (-2.071190 + u * (4.434685 - u * 2.706056))));
        double a1 = m[n-2] / std::sqrt(mm) + u * (0.042981 + u * (-0.293762 + u * (-1.752461 + u * (5.682633 - u * 3.582633))));
        int k = n > 5 ? 2 : 1;
        double top = mm - 2 * m[n-1] * m[n-1], bottom = 1 - 2 * an * an;
        if (k == 2) { top -= 2 * m[n-2] * m[n-2]; bottom -= 2 * a1 * a1; }
        for (int i = 0; i < n; ++i) a[i] = m[i] / std::sqrt(top / bottom);
        a[n-1] = an; a[0] = -an;
        if (k == 2) { a[n-2] = a1; a[1] = -a1; }
    }
    double mx = mean(x), num_ = 0, den = 0;
    for (int i = 0; i < n; ++i) { num_ += a[i] * x[i]; den += (x[i] - mx) * (x[i] - mx); }
    double W = std::min(1.0, num_ * num_ / den), p;
    if (n == 3) p = std::max(0.0, 6 / PI * (std::asin(std::sqrt(W)) - std::asin(std::sqrt(0.75))));
    else {
        double z;
        if (n <= 11) {
            double g = -2.273 + 0.459 * n, mu = 0.5440 - 0.39978 * n + 0.025054 * n * n - 0.0006714 * n * n * n;
            double s = std::exp(1.3822 - 0.77857 * n + 0.062767 * n * n - 0.0020322 * n * n * n);
            z = (-std::log(g - std::log(1 - W)) - mu) / s;
        } else {
            double L = std::log(double(n)), mu = -1.5861 - 0.31082 * L - 0.083751 * L * L + 0.0038915 * L * L * L;
            z = (std::log(1 - W) - mu) / std::exp(-0.4803 - 0.082676 * L + 0.0030302 * L * L);
        }
        p = 0.5 * std::erfc(z / std::sqrt(2.0));
    }
    return out({{"n", double(n)}, {"Shapiro-Wilk W", W}, {"Sig.", p}});
}

std::vector<Calc> calcs() {
    return {
    {"Energy", "Kinetic", {"Massa (kg)", "Kecepatan (m/s)"}, [](const V& a) {
        double v = num(a[1]); return out({{"Ek (J)", 0.5 * positive(a[0]) * v * v}}); }},
    {"Energy", "Potential", {"Massa (kg)", "Tinggi (m)"}, [](const V& a) {
        return out({{"Ep (J)", positive(a[0]) * G * num(a[1])}}); }},
    {"Energy", "Mechanical", {"Massa (kg)", "Kecepatan (m/s)", "Tinggi (m)"}, [](const V& a) {
        double m = positive(a[0]), v = num(a[1]), k = 0.5 * m * v * v, p = m * G * num(a[2]);
        return out({{"Ek (J)", k}, {"Ep (J)", p}, {"Em (J)", k + p}}); }},
    units("Length", {{"mm", .001}, {"cm", .01}, {"m", 1}, {"km", 1000}, {"in", .0254}, {"ft", .3048}, {"mi", 1609.344}}),
    units("Mass", {{"mg", 1e-6}, {"g", .001}, {"kg", 1}, {"ton", 1000}, {"lb", .45359237}}),
    units("Time", {{"ms", .001}, {"s", 1}, {"min", 60}, {"h", 3600}, {"day", 86400}}),
    units("Speed", {{"m/s", 1}, {"km/h", 1 / 3.6}, {"mph", .44704}, {"knot", 1852.0 / 3600}}),
    units("Area", {{"cm2", 1e-4}, {"m2", 1}, {"km2", 1e6}, {"ha", 1e4}}),
    {"Vector", "A and B", {"A as x,y,z", "B as x,y,z"}, [](const V& a) {
        V p = split(a[0], ','), q = split(a[1], ',');
        if (p.size() != 3 || q.size() != 3) fail("Enter x,y,z (2D: z = 0)");
        double x = num(p[0]), y = num(p[1]), z = num(p[2]), u = num(q[0]), v = num(q[1]), w = num(q[2]);
        double dot = x * u + y * v + z * w, A = std::sqrt(x * x + y * y + z * z), B = std::sqrt(u * u + v * v + w * w);
        std::string r = out({{"Sum x", x + u}, {"Sum y", y + v}, {"Sum z", z + w},
            {"A-B x", x - u}, {"A-B y", y - v}, {"A-B z", z - w}, {"|A|", A}, {"|B|", B}, {"Dot", dot},
            {"Cross x", y * w - z * v}, {"Cross y", z * u - x * w}, {"Cross z", x * v - y * u}});
        if (A > 0 && B > 0) r += out({{"Angle (deg)", std::acos(std::fmax(-1.0, std::fmin(1.0, dot / (A * B)))) * 180 / PI}});
        return r; }},
    {"Vector", "From magnitude and angle", {"Magnitude", "Angle from +x (deg)", "Elevation from xy-plane (deg)"}, [](const V& a) {
        double m = positive(a[0]), t = num(a[1]) * PI / 180, e = num(a[2]) * PI / 180;
        auto z0 = [m](double v) { return std::fabs(v) < 1e-12 * m ? 0.0 : v; };
        return out({{"x", z0(m*std::cos(e)*std::cos(t))}, {"y", z0(m*std::cos(e)*std::sin(t))}, {"z", z0(m*std::sin(e))}}); }},
    {"Vector", "Magnitude and direction", {"A as x,y,z"}, [](const V& a) {
        Vec p = vec(a[0]); double m = len(p);
        if (m == 0) fail("The zero vector has no direction");
        double xy = std::atan2(p[1], p[0]) * 180 / PI;
        return out({{"|A|", m}, {"Unit x", p[0]/m}, {"Unit y", p[1]/m}, {"Unit z", p[2]/m},
            {"Angle in xy-plane (deg)", xy < 0 ? xy + 360 : xy}, {"Angle with x (deg)", deg(p[0]/m)},
            {"Angle with y (deg)", deg(p[1]/m)}, {"Angle with z (deg)", deg(p[2]/m)}}); }},
    {"Vector", "Scale", {"A as x,y,z", "Scalar k"}, [](const V& a) {
        Vec p = vec(a[0]); double k = num(a[1]);
        return out({{"kA x", k*p[0]}, {"kA y", k*p[1]}, {"kA z", k*p[2]}, {"|kA|", std::fabs(k)*len(p)}}); }},
    {"Vector", "Resultant of many", {"Vectors (x,y,z; x,y,z; ...)"}, [](const V& a) {
        Vec r = {0, 0, 0}; int n = 0;
        for (auto& part : split(a[0], ';')) {
            if (part.empty()) continue;
            Vec p = vec(part); ++n;
            for (int i = 0; i < 3; ++i) r[i] += p[i];
        }
        if (!n) fail("Enter at least one vector");
        double xy = std::atan2(r[1], r[0]) * 180 / PI;
        return out({{"Count", double(n)}, {"R x", r[0]}, {"R y", r[1]}, {"R z", r[2]}, {"|R|", len(r)},
            {"Angle in xy-plane (deg)", xy < 0 ? xy + 360 : xy}}); }},
    {"Vector", "Projection", {"A as x,y,z", "B as x,y,z"}, [](const V& a) {
        Vec p = vec(a[0]), q = vec(a[1]); double bb = dot3(q, q);
        if (bb == 0) fail("B cannot be the zero vector");
        double k = dot3(p, q) / bb;
        Vec r = {p[0]-k*q[0], p[1]-k*q[1], p[2]-k*q[2]};
        return out({{"Scalar projection of A on B", dot3(p, q)/std::sqrt(bb)}, {"Parallel x", k*q[0]}, {"Parallel y", k*q[1]},
            {"Parallel z", k*q[2]}, {"Perpendicular x", r[0]}, {"Perpendicular y", r[1]}, {"Perpendicular z", r[2]}}); }},
    {"Vector", "Area and relations", {"A as x,y,z", "B as x,y,z"}, [](const V& a) {
        Vec p = vec(a[0]), q = vec(a[1]); double area = len(cross(p, q)), m = len(p)*len(q);
        if (m == 0) fail("Use two non-zero vectors");
        return out({{"Parallelogram area", area}, {"Triangle area", area/2}, {"Angle (deg)", deg(dot3(p, q)/m)},
            {"Parallel (1 = yes)", double(area <= 1e-9*m)}, {"Perpendicular (1 = yes)", double(std::fabs(dot3(p, q)) <= 1e-9*m)}}); }},
    {"Vector", "Distance and midpoint", {"A as x,y,z", "B as x,y,z"}, [](const V& a) {
        Vec p = vec(a[0]), q = vec(a[1]); Vec d = {q[0]-p[0], q[1]-p[1], q[2]-p[2]};
        return out({{"AB x", d[0]}, {"AB y", d[1]}, {"AB z", d[2]}, {"Distance", len(d)},
            {"Midpoint x", (p[0]+q[0])/2}, {"Midpoint y", (p[1]+q[1])/2}, {"Midpoint z", (p[2]+q[2])/2}}); }},
    {"Vector", "Triple product", {"A as x,y,z", "B as x,y,z", "C as x,y,z"}, [](const V& a) {
        double t = dot3(vec(a[0]), cross(vec(a[1]), vec(a[2])));
        return out({{"A . (B x C)", t}, {"Parallelepiped volume", std::fabs(t)}, {"Coplanar (1 = yes)", double(std::fabs(t) < 1e-9)}}); }},
    {"Pythagoras", "Hypotenuse", {"Side a", "Side b"}, [](const V& a) {
        double x = positive(a[0]), y = positive(a[1]), A = std::atan2(x, y) * 180 / PI;
        return out({{"c", std::hypot(x, y)}, {"Angle A (deg)", A}, {"Angle B (deg)", 90 - A}}); }},
    {"Pythagoras", "Missing side", {"Hypotenuse c", "Side a"}, [](const V& a) {
        double c = positive(a[0]), x = positive(a[1]);
        if (x >= c) fail("c must be longer than a");
        return out({{"b", std::sqrt(c * c - x * x)}}); }},
    {"Pythagoras", "Sin, cos, tan", {"Angle (deg)"}, [](const V& a) {
        double d = num(a[0]), r = d * PI / 180;
        std::string s = out({{"sin", std::sin(r)}, {"cos", std::cos(r)}});
        return s + (std::fabs(std::cos(r)) < 1e-12 ? "tan is undefined\n" : out({{"tan", std::tan(r)}})); }},
    {"Kinematics", "Uniform motion", {"Kecepatan (m/s)", "Time (s)"}, [](const V& a) {
        return out({{"Distance (m)", num(a[0]) * positive(a[1])}}); }},
    {"Kinematics", "Uniform acceleration", {"Initial velocity (m/s)", "Acceleration (m/s2)", "Time (s)"}, [](const V& a) {
        double v = num(a[0]), ac = num(a[1]), t = positive(a[2]);
        return out({{"Final velocity (m/s)", v + ac * t}, {"Displacement (m)", v * t + 0.5 * ac * t * t}}); }},
    {"Kinematics", "Free fall", {"Tinggi (m)"}, [](const V& a) {
        double h = positive(a[0]);
        return out({{"Time (s)", std::sqrt(2 * h / G)}, {"Impact speed (m/s)", std::sqrt(2 * G * h)}}); }},
    {"Kinematics", "Projectile", {"Initial velocity (m/s)", "Angle (deg)"}, [](const V& a) {
        double v = positive(a[0]), r = num(a[1]) * PI / 180, vy = v * std::sin(r);
        if (vy < 0) fail("Angle must be between 0 and 180");
        return out({{"Flight time (s)", 2 * vy / G}, {"Max height (m)", vy * vy / (2 * G)},
                    {"Horizontal range (m)", v * std::cos(r) * 2 * vy / G}}); }},
    {"Statistics", "Descriptive", {"*CSV data (first row = names)", "Column number"}, [](const V& a) {
        auto x = table(a[0], {a[1]})[0];
        std::sort(x.begin(), x.end());
        size_t n = x.size();
        return out({{"n", double(n)}, {"Mean", mean(x)}, {"Median", (x[(n - 1) / 2] + x[n / 2]) / 2},
                    {"Std dev", std::sqrt(cov(x, x))}, {"Min", x.front()}, {"Max", x.back()}}); }},
    {"Statistics", "Correlation and linear regression", {"*CSV data", "X column", "Y column"}, [](const V& a) {
        auto c = table(a[0], {a[1], a[2]});
        double vx = cov(c[0], c[0]), vy = cov(c[1], c[1]), xy = cov(c[0], c[1]);
        if (vx == 0 || vy == 0) fail("A column has no variation");
        double r = xy / std::sqrt(vx * vy), slope = xy / vx;
        return out({{"Pearson r", r}, {"R squared", r * r}, {"Slope", slope},
                    {"Intercept", mean(c[1]) - slope * mean(c[0])}}); }},
    {"Statistics", "Reliability (Cronbach)", {"*CSV data", "Item columns, e.g. 1,2,3"}, [](const V& a) {
        auto c = table(a[0], split(a[1], ','));
        if (c.size() < 2) fail("Choose at least 2 items");
        std::vector<double> total(c[0].size(), 0);
        double sum = 0;
        for (auto& col : c) {
            sum += cov(col, col);
            for (size_t i = 0; i < col.size(); ++i) total[i] += col[i];
        }
        double vt = cov(total, total), k = c.size();
        if (vt == 0) fail("Total score has no variation");
        return out({{"Cronbach alpha", k / (k - 1) * (1 - sum / vt)}}); }},
    {"Statistics", "Frequencies", {"*CSV data", "Column number"}, [](const V& a) {
        auto x = table(a[0], {a[1]})[0];
        std::map<double, int> f; for (double v : x) ++f[v];
        std::ostringstream o;
        for (auto& k : f) o << "Value " << k.first << " = " << k.second << " (" << 100.0 * k.second / x.size() << "%)\n";
        return o.str(); }},
    {"Statistics", "Independent t-test (Welch)", {"*CSV data", "Test column", "Group column"}, [](const V& a) {
        auto g = groups(a);
        if (g.size() != 2) fail("The group variable needs exactly 2 values");
        auto &x = g.begin()->second, &y = g.rbegin()->second;
        if (x.size() < 2 || y.size() < 2) fail("Each group needs at least 2 rows");
        double p = cov(x, x) / x.size(), q = cov(y, y) / y.size();
        if (p + q == 0) fail("No variation in the data");
        double t = (mean(x) - mean(y)) / std::sqrt(p + q);
        double df = (p + q) * (p + q) / (p * p / (x.size() - 1) + q * q / (y.size() - 1));
        return out({{"Mean group 1", mean(x)}, {"Mean group 2", mean(y)}, {"t", t}, {"df", df},
                    {"Sig. (2-tailed)", ibeta(df / 2, 0.5, df / (df + t * t))}}); }},
    {"Statistics", "Paired t-test", {"*CSV data", "Before column", "After column"}, [](const V& a) {
        auto c = table(a[0], {a[1], a[2]});
        std::vector<double> d; for (size_t i = 0; i < c[0].size(); ++i) d.push_back(c[0][i] - c[1][i]);
        double var = cov(d, d), df = d.size() - 1;
        if (var == 0) fail("All differences are identical");
        double t = mean(d) / std::sqrt(var / d.size());
        return out({{"Mean difference", mean(d)}, {"t", t}, {"df", df},
                    {"Sig. (2-tailed)", ibeta(df / 2, 0.5, df / (df + t * t))}}); }},
    {"Statistics", "One-way ANOVA", {"*CSV data", "Test column", "Group column"}, [](const V& a) {
        auto g = groups(a);
        std::vector<double> all; for (auto& k : g) all.insert(all.end(), k.second.begin(), k.second.end());
        if (g.size() < 2 || all.size() <= g.size()) fail("Need 2 or more groups with repeated rows");
        double between = 0, within = 0, m = mean(all);
        for (auto& k : g) {
            double gm = mean(k.second);
            between += k.second.size() * (gm - m) * (gm - m);
            for (double v : k.second) within += (v - gm) * (v - gm);
        }
        if (within == 0) fail("No variation inside the groups");
        double d1 = g.size() - 1, d2 = all.size() - g.size(), F = (between / d1) / (within / d2);
        return out({{"Sum of squares between", between}, {"Sum of squares within", within}, {"df between", d1},
                    {"df within", d2}, {"F", F}, {"Sig.", ibeta(d2 / 2, d1 / 2, d2 / (d2 + d1 * F))}}); }},
    {"Statistics", "Chi-square", {"*CSV data", "Row column", "Second column"}, [](const V& a) {
        auto c = table(a[0], {a[1], a[2]});
        std::map<double, double> r, k; std::map<std::pair<double, double>, double> o;
        double n = c[0].size(), chi = 0;
        for (size_t i = 0; i < c[0].size(); ++i) { ++r[c[0][i]]; ++k[c[1][i]]; ++o[{c[0][i], c[1][i]}]; }
        if (r.size() < 2 || k.size() < 2) fail("Each variable needs at least 2 categories");
        for (auto& i : r) for (auto& j : k) {
            double e = i.second * j.second / n, d = o[{i.first, j.first}] - e;
            chi += d * d / e;
        }
        double df = (r.size() - 1) * (k.size() - 1);
        return out({{"Chi-square", chi}, {"df", df}, {"Sig.", chiP(chi, df)}}); }},
    {"Statistics", "Explore", {"*CSV data", "Column number"}, [](const V& a) {
        auto x = table(a[0], {a[1]})[0];
        std::sort(x.begin(), x.end());
        double n = x.size(), m = mean(x), var = cov(x, x), sd = std::sqrt(var), se = sd / std::sqrt(n), s3 = 0, s4 = 0;
        double lo = 0, hi = 1000;
        for (int i = 0; i < 100; ++i) { double t = (lo + hi) / 2; (tP(t, n - 1) > 0.05 ? lo : hi) = t; }
        std::string r = out({{"n", n}, {"Mean", m}, {"Std error", se}, {"95% CI lower", m - lo * se}, {"95% CI upper", m + lo * se},
            {"Variance", var}, {"Std dev", sd}, {"Sum", m * n}, {"Range", x.back() - x.front()},
            {"Q1", percentile(x, .25)}, {"Median", percentile(x, .5)}, {"Q3", percentile(x, .75)}});
        if (sd > 0) {
            for (double v : x) { double z = (v - m) / sd; s3 += z * z * z; s4 += z * z * z * z; }
            if (n > 2) r += row("Skewness", n / ((n - 1) * (n - 2)) * s3);
            if (n > 3) r += row("Kurtosis", n * (n + 1) / ((n - 1) * (n - 2) * (n - 3)) * s4 - 3 * (n - 1) * (n - 1) / ((n - 2) * (n - 3)));
        }
        return r; }},
    {"Statistics", "Normality (Shapiro-Wilk)", {"*CSV data", "Column number"}, [](const V& a) {
        return shapiro(table(a[0], {a[1]})[0]); }},
    {"Statistics", "One-sample t-test", {"*CSV data", "Column number", "Test value"}, [](const V& a) {
        auto x = table(a[0], {a[1]})[0];
        double var = cov(x, x), diff = mean(x) - num(a[2]), df = x.size() - 1;
        if (var == 0) fail("A column has no variation");
        double t = diff / std::sqrt(var / x.size());
        return out({{"Mean", mean(x)}, {"Mean difference", diff}, {"t", t}, {"df", df}, {"Sig. (2-tailed)", tP(t, df)}}); }},
    {"Statistics", "Levene (homogeneity)", {"*CSV data", "Test column", "Group column"}, [](const V& a) {
        auto g = groups(a);
        double n = 0, total = 0, between = 0, within = 0;
        for (auto& k : g) { double m = mean(k.second); for (auto& v : k.second) { v = std::fabs(v - m); total += v; ++n; } }
        if (g.size() < 2 || n <= g.size()) fail("Need 2 or more groups with repeated rows");
        for (auto& k : g) { double m = mean(k.second); between += k.second.size() * (m - total / n) * (m - total / n);
            for (double v : k.second) within += (v - m) * (v - m); }
        if (within == 0) fail("No variation inside the groups");
        double d1 = g.size() - 1, d2 = n - g.size(), F = (between / d1) / (within / d2);
        return out({{"Levene F", F}, {"df1", d1}, {"df2", d2}, {"Sig.", fP(F, d1, d2)}}); }},
    {"Statistics", "Spearman correlation", {"*CSV data", "X column", "Y column"}, [](const V& a) {
        auto c = table(a[0], {a[1], a[2]});
        double ties, n = c[0].size();
        Data x = ranks(c[0], ties), y = ranks(c[1], ties);
        double vx = cov(x, x), vy = cov(y, y);
        if (vx == 0 || vy == 0) fail("A column has no variation");
        double r = cov(x, y) / std::sqrt(vx * vy);
        std::string s = out({{"n", n}, {"Spearman rho", r}});
        if (n > 2) s += row("Sig. (2-tailed)", std::fabs(r) >= 1 - 1e-12 ? 0 : tP(r * std::sqrt((n - 2) / (1 - r * r)), n - 2));
        return s; }},
    {"Statistics", "Multiple linear regression", {"*CSV data", "Dependent column", "Item columns (predictors)"}, [](const V& a) {
        V picks = split(a[2], ','), all = {a[1]};
        for (auto& p : picks) { if (p == a[1]) fail("The dependent variable cannot also be a predictor"); all.push_back(p); }
        auto c = table(a[0], all);
        size_t n = c[0].size(), k = picks.size(), q = k + 1;
        if (!k || n <= q) fail("Need predictors and more rows than predictors + 1");
        std::vector<Data> M(q, Data(2 * q, 0)); Data xy(q, 0), b(q, 0);
        auto X = [&](size_t i, size_t j) { return j ? c[j][i] : 1.0; };
        for (size_t i = 0; i < n; ++i) for (size_t r = 0; r < q; ++r) {
            xy[r] += X(i, r) * c[0][i];
            for (size_t s = 0; s < q; ++s) M[r][s] += X(i, r) * X(i, s);
        }
        Data scale(q); for (size_t r = 0; r < q; ++r) { scale[r] = M[r][r]; M[r][q + r] = 1; }
        for (size_t col = 0; col < q; ++col) {  // Gauss-Jordan inverse of X'X
            size_t p = col; for (size_t r = col + 1; r < q; ++r) if (std::fabs(M[r][col]) > std::fabs(M[p][col])) p = r;
            std::swap(M[p], M[col]);
            double d = M[col][col];
            if (std::fabs(d) <= 1e-10 * scale[col]) fail("Predictors are constant or perfectly collinear");
            for (double& v : M[col]) v /= d;
            for (size_t r = 0; r < q; ++r) if (r != col) { double f = M[r][col]; for (size_t s = 0; s < 2 * q; ++s) M[r][s] -= f * M[col][s]; }
        }
        for (size_t r = 0; r < q; ++r) for (size_t s = 0; s < q; ++s) b[r] += M[r][q + s] * xy[s];
        double sse = 0, sst = 0, my = mean(c[0]);
        for (size_t i = 0; i < n; ++i) { double fit = 0; for (size_t j = 0; j < q; ++j) fit += b[j] * X(i, j);
            sse += (c[0][i] - fit) * (c[0][i] - fit); sst += (c[0][i] - my) * (c[0][i] - my); }
        if (sst == 0) fail("The dependent variable has no variation");
        double df = n - q, r2 = 1 - sse / sst, F = ((sst - sse) / k) / (sse / df);
        std::string s = out({{"R squared", r2}, {"Adjusted R squared", 1 - (1 - r2) * (n - 1) / df},
            {"Std error of estimate", std::sqrt(sse / df)}, {"F", F}, {"Sig. F", sse > 0 ? fP(F, k, df) : 0}});
        for (size_t j = 0; j < q; ++j) {
            std::string name = j ? "column " + picks[j - 1] : "constant";
            double se = std::sqrt(sse / df * M[j][q + j]);
            s += row("B " + name, b[j]);
            if (se > 0) s += row("t " + name, b[j] / se) + row("Sig. " + name, tP(b[j] / se, df));
        }
        return s; }},
    {"Statistics", "Mann-Whitney U", {"*CSV data", "Test column", "Group column"}, [](const V& a) {
        auto g = groups(a);
        if (g.size() != 2) fail("The group variable needs exactly 2 values");
        Data all = g.begin()->second; double n1 = all.size(), ties, R = 0;
        all.insert(all.end(), g.rbegin()->second.begin(), g.rbegin()->second.end());
        double n = all.size(), n2 = n - n1;
        Data r = ranks(all, ties); for (int i = 0; i < n1; ++i) R += r[i];
        double U = R - n1 * (n1 + 1) / 2, var = n1 * n2 / 12 * (n + 1 - ties / (n * (n - 1)));
        if (var <= 0) fail("No variation in the data");
        double z = (std::min(U, n1 * n2 - U) - n1 * n2 / 2) / std::sqrt(var);
        return out({{"Mean rank group 1", R / n1}, {"Mean rank group 2", (n * (n + 1) / 2 - R) / n2},
            {"U", std::min(U, n1 * n2 - U)}, {"Z", z}, {"Asymp. Sig. (2-tailed)", zP(z)}}); }},
    {"Statistics", "Wilcoxon signed-rank", {"*CSV data", "Before column", "After column"}, [](const V& a) {
        auto c = table(a[0], {a[1], a[2]});
        Data d, mag; for (size_t i = 0; i < c[0].size(); ++i) { double v = c[1][i] - c[0][i]; if (v != 0) { d.push_back(v); mag.push_back(std::fabs(v)); } }
        if (d.empty()) fail("All differences are zero");
        double ties, n = d.size(), pos = 0;
        Data r = ranks(mag, ties); for (size_t i = 0; i < d.size(); ++i) if (d[i] > 0) pos += r[i];
        double neg = n * (n + 1) / 2 - pos, var = n * (n + 1) * (2 * n + 1) / 24 - ties / 48;
        double z = (std::min(pos, neg) - n * (n + 1) / 4) / std::sqrt(var);
        return out({{"Non-zero pairs", n}, {"Positive rank sum", pos}, {"Negative rank sum", neg}, {"Z", z}, {"Asymp. Sig. (2-tailed)", zP(z)}}); }},
    {"Statistics", "Kruskal-Wallis", {"*CSV data", "Test column", "Group column"}, [](const V& a) {
        auto g = groups(a);
        if (g.size() < 2) fail("Need 2 or more groups");
        Data all; for (auto& k : g) all.insert(all.end(), k.second.begin(), k.second.end());
        double n = all.size(), ties, H = 0; size_t i = 0;
        Data r = ranks(all, ties);
        for (auto& k : g) { double R = 0; for (size_t j = 0; j < k.second.size(); ++j) R += r[i++]; H += R * R / k.second.size(); }
        double fix = 1 - ties / (n * n * n - n);
        if (fix <= 0) fail("No variation in the data");
        H = (12 / (n * (n + 1)) * H - 3 * (n + 1)) / fix;
        return out({{"Kruskal-Wallis H", H}, {"df", double(g.size() - 1)}, {"Asymp. Sig.", chiP(H, g.size() - 1)}}); }},
    };
}

#include "ai.hpp"
#include "auth.hpp"

#include <fstream>
#include <mutex>
#ifdef _WIN32
#define popen _popen
#define pclose _pclose
#endif

// Runs the student's Python code line by line and records variables at each step.
const char* TRACER = R"PY(
import sys, json, io, contextlib
try:
    import signal
    signal.alarm(5)
except (ImportError, AttributeError):
    pass
steps, buf, error = [], io.StringIO(), None
def tracer(frame, event, arg):
    if frame.f_code.co_filename != '<lab>':
        return None
    if event in ('line', 'return'):
        if len(steps) >= 400:
            raise RuntimeError('Stopped after 400 steps')
        seen = {k: repr(v)[:80] for k, v in list(frame.f_locals.items())
                if not k.startswith('__') and not callable(v) and type(v).__name__ != 'module'}
        steps.append({'line': frame.f_lineno, 'vars': seen, 'out': buf.getvalue()[-2000:], 'where': frame.f_code.co_name})
    return tracer
sys.stdin = io.StringIO()
try:
    code = compile(open(sys.argv[1], encoding='utf-8').read(), '<lab>', 'exec')
    with contextlib.redirect_stdout(buf):
        sys.settrace(tracer)
        try:
            exec(code, {'__name__': '__main__'})
        finally:
            sys.settrace(None)
except BaseException as e:
    error = type(e).__name__ + ': ' + str(e)
print(json.dumps({'steps': steps, 'out': buf.getvalue()[-4000:], 'error': error}))
)PY";

std::string debugPython(const std::string& code) {
    static std::mutex lock;
    std::lock_guard<std::mutex> guard(lock);
    // Temporary folder from the environment, so <filesystem> is not needed.
    const char* env = std::getenv("TMPDIR");
    if (!env || !*env) env = std::getenv("TEMP");
    std::string dir = env && *env ? env : "/tmp";
    std::string tracer = dir + "/calcyulus_tracer.py", user = dir + "/calcyulus_code.py";
    std::ofstream(tracer) << TRACER;
    std::ofstream(user) << code;
#ifdef _WIN32
    std::string cmd = "python \"" + tracer + "\" \"" + user + "\"";
#else
    std::string cmd = "python3 \"" + tracer + "\" \"" + user + "\" < /dev/null";
#endif
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) fail("Cannot start Python");
    std::string result; char buffer[4096];
    while (size_t n = fread(buffer, 1, sizeof buffer, pipe)) result.append(buffer, n);
    pclose(pipe);
    if (!json::accept(result)) fail("Python did not finish within 5 seconds, or Python 3 is not installed");
    return result;
}

int PORT = 8080;

const char* PAGE = R"HTML(<!doctype html><html lang="id"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Calcyulus</title>
<link rel="icon" href="data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 24 24%22><rect width=%2224%22 height=%2224%22 rx=%226%22 fill=%22%23000%22/><text x=%2212%22 y=%2219%22 text-anchor=%22middle%22 font-family=%22Times New Roman%22 font-size=%2221%22 fill=%22white%22>C</text></svg>">
<style>
:root{color-scheme:light;--bg:#f5f5f5;--surface:#ffffff;--surface2:#f8f8f8;--ink:#202020;--muted:#707070;--line:#e6e6e6;--line2:#d8d8d8;--accent:#5d5d5d;--accent2:#7e7e7e;--soft:#ededed;--err:#4c4c4c;--errbg:#f3f3f3;--shadow:0 1px 2px #2727270a,0 10px 30px #2727270f;--top:rgba(255,255,255,.86)}
:root[data-theme=dark]{color-scheme:dark;--bg:#101010;--surface:#191919;--surface2:#202020;--ink:#ececec;--muted:#a1a1a1;--line:#2c2c2c;--line2:#3a3a3a;--accent:#969696;--accent2:#a7a7a7;--soft:#2a2a2a;--err:#a1a1a1;--errbg:#242424;--shadow:0 1px 2px #00000044,0 10px 30px #00000055;--top:rgba(22,22,22,.88)}
*{box-sizing:border-box}
html,body{margin:0}
body{background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;min-height:100vh;-webkit-font-smoothing:antialiased}
button,input,select,textarea{font:inherit;color:inherit}
button{cursor:pointer}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.top{position:sticky;top:0;z-index:20;display:flex;align-items:center;gap:14px;height:60px;padding:0 18px;background:var(--top);backdrop-filter:blur(14px) saturate(160%);-webkit-backdrop-filter:blur(14px) saturate(160%);border-bottom:1px solid var(--line)}
.brand{display:flex;align-items:center;gap:10px;font-weight:650;letter-spacing:-.01em;white-space:nowrap;font-size:15px}
.brand .mark{width:34px;height:34px;border-radius:10px;background:var(--accent);color:#ffffff;display:grid;place-items:center}
.brand small{display:block;font-weight:500;font-size:11px;color:var(--muted);letter-spacing:.03em}
.menu{display:flex;align-items:center;gap:2px;margin:0 auto;padding:4px;border:1px solid var(--line);border-radius:14px;background:var(--surface2)}
.sep{width:1px;height:22px;background:var(--line2);margin:0 4px}
.ico{position:relative;width:40px;height:38px;border:0;border-radius:10px;background:transparent;color:var(--muted);display:grid;place-items:center;transition:background-color .18s ease,color .18s ease,transform .18s ease}
.ico svg{width:20px;height:20px;transition:transform .2s cubic-bezier(.2,.8,.2,1)}
.ico:hover{background:var(--soft);color:var(--accent)}
.ico:hover svg{transform:translateY(-1px) scale(1.06)}
.ico:active{transform:scale(.94)}
.ico.on{background:var(--accent);color:#ffffff;box-shadow:0 4px 12px color-mix(in srgb,var(--accent) 35%,transparent)}
.ico::after{content:attr(data-tip);position:absolute;top:calc(100% + 9px);left:50%;transform:translate(-50%,-4px);background:var(--ink);color:var(--bg);font-size:12px;font-weight:500;padding:5px 9px;border-radius:7px;white-space:nowrap;opacity:0;pointer-events:none;transition:opacity .16s ease,transform .16s ease;z-index:30}
.ico::before{content:"";position:absolute;top:calc(100% + 4px);left:50%;transform:translateX(-50%);border:5px solid transparent;border-bottom-color:var(--ink);opacity:0;transition:opacity .16s ease;pointer-events:none}
.ico:hover::after,.ico:focus-visible::after{opacity:1;transform:translate(-50%,0)}
.ico:hover::before,.ico:focus-visible::before{opacity:1}
.menu .ico:first-child::after{left:0;transform:translate(0,-4px)}.menu .ico:first-child:hover::after{transform:none}
.right{display:flex;align-items:center;gap:6px}
.chip{font-size:12px;color:var(--muted);padding:4px 10px;border-radius:99px;background:var(--surface2);border:1px solid var(--line);white-space:nowrap;font-variant-numeric:tabular-nums}
.wrap{max-width:1280px;margin:0 auto;padding:22px 20px 40px}
.head{display:flex;align-items:flex-end;justify-content:space-between;gap:12px;margin:0 2px 16px;flex-wrap:wrap}
.head h1{margin:0;font-size:22px;letter-spacing:-.02em}
.head p{margin:2px 0 0;color:var(--muted);font-size:13px}
.card{background:var(--surface);border:1px solid var(--line);border-radius:16px;box-shadow:var(--shadow)}
.cols{display:grid;grid-template-columns:minmax(320px,400px) 1fr;gap:18px;align-items:start}
.side{display:grid;gap:18px}
.panel-h{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:12px 16px;border-bottom:1px solid var(--line);flex-wrap:wrap}
.panel-h h2{margin:0;font-size:14px;font-weight:650;display:flex;align-items:center;gap:8px}
.panel-h h2 svg{width:18px;height:18px;color:var(--accent)}
.pills{display:flex;flex-wrap:wrap;gap:6px;padding:12px 16px 0}
.pill{border:1px solid var(--line2);background:var(--surface);color:var(--muted);border-radius:99px;padding:5px 12px;font-size:13px;transition:background-color .16s,color .16s,border-color .16s,transform .16s}
.pill:hover{border-color:var(--accent);color:var(--accent)}
.pill:active{transform:scale(.96)}
.pill.on{background:var(--soft);border-color:var(--accent);color:var(--accent);font-weight:600}
.form{display:grid;gap:14px;padding:16px}
.field{display:grid;gap:6px}
.field label{font-size:12.5px;font-weight:600;color:var(--muted)}
input,select,textarea{width:100%;padding:9px 11px;border:1px solid var(--line2);border-radius:10px;background:var(--surface2);transition:border-color .16s,box-shadow .16s,background-color .16s}
input:focus,select:focus,textarea:focus{outline:none;border-color:var(--accent);box-shadow:0 0 0 3px color-mix(in srgb,var(--accent) 18%,transparent);background:var(--surface)}
textarea{min-height:110px;resize:vertical}
select[multiple]{min-height:120px}
.note{font-size:12.5px;color:var(--muted);padding:9px 11px;border-radius:10px;background:var(--surface2);border:1px dashed var(--line2)}
.actions{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.btn{border:1px solid var(--line2);background:var(--surface);border-radius:10px;padding:8px 14px;font-size:13px;font-weight:550;display:inline-flex;align-items:center;gap:7px;transition:background-color .16s,border-color .16s,color .16s,transform .16s,opacity .16s}
.btn svg{width:16px;height:16px}
.btn:hover{border-color:var(--accent);color:var(--accent)}
.btn:active{transform:scale(.97)}
.btn.primary{background:var(--accent);border-color:var(--accent);color:#ffffff}
.btn.primary:hover{background:var(--accent2);color:#ffffff}
.btn:disabled{opacity:.55;cursor:progress}
.btn.sm{padding:5px 10px;font-size:12.5px;border-radius:8px}
kbd{font:11px ui-monospace,monospace;border:1px solid #ffffff66;border-radius:4px;padding:0 4px;opacity:.85}
.results{display:grid;gap:18px}
.metrics{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px;padding:16px}
.metric{padding:12px 14px;border-radius:12px;background:var(--surface2);border:1px solid var(--line);transition:transform .18s,border-color .18s}
.metric:hover{transform:translateY(-2px);border-color:var(--accent2)}
.metric .k{font-size:12px;color:var(--muted);font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.metric .v{font:650 22px/1.3 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;letter-spacing:-.02em;margin-top:2px;word-break:break-all;font-variant-numeric:tabular-nums}
.metric .x{font-size:12px;color:var(--muted)}
.sig{color:var(--accent)}
.err{margin:16px;padding:12px 14px;border-radius:12px;background:var(--errbg);color:var(--err);border:1px solid color-mix(in srgb,var(--err) 25%,transparent);font-weight:550}
.raw{margin:0 16px 16px;border:1px solid var(--line);border-radius:10px;background:var(--surface2)}
.raw summary{cursor:pointer;padding:8px 12px;font-size:12.5px;color:var(--muted);font-weight:600}
.raw pre,.pre{margin:0;padding:10px 12px;font:12.5px/1.55 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;white-space:pre-wrap;overflow:auto}
.viz{padding:0 16px 16px}
.viz svg{width:100%;height:auto;display:block;border-radius:12px;background:var(--surface2);border:1px solid var(--line);color:var(--ink)}
.viz text{font:11px system-ui;fill:var(--muted)}
.empty{padding:40px 20px;text-align:center;color:var(--muted)}
.empty svg{width:40px;height:40px;color:var(--line2);margin-bottom:8px}
.ai{margin:0 16px 16px;padding:12px 14px;border-radius:12px;background:var(--soft);white-space:pre-wrap}
.hist{list-style:none;margin:0;padding:8px;display:grid;gap:4px;max-height:420px;overflow:auto}
.hist li{display:grid;grid-template-columns:1fr auto;gap:2px 8px;padding:8px 10px;border-radius:10px;transition:background-color .16s}
.hist li:hover{background:var(--surface2)}
.hist b{font-size:13px;font-weight:600}
.hist small{color:var(--muted);font-size:11.5px;font-variant-numeric:tabular-nums}
.hist span{grid-column:1/-1;color:var(--muted);font:12px ui-monospace,monospace;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.fade{animation:in .26s cubic-bezier(.2,.8,.2,1) both}
@keyframes in{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
.pop{animation:pop .24s cubic-bezier(.2,.8,.2,1) both}
@keyframes pop{from{opacity:0;transform:translateY(8px) scale(.985)}to{opacity:1;transform:none}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
.toolbar{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.grid{overflow:auto;max-height:calc(100vh - 230px);border-radius:0 0 16px 16px}
table.dt{border-collapse:separate;border-spacing:0;width:100%;font-variant-numeric:tabular-nums}
table.dt th,table.dt td{border-bottom:1px solid var(--line);border-right:1px solid var(--line);padding:0;text-align:left}
table.dt th{position:sticky;top:0;z-index:1;background:var(--surface2);padding:8px 12px;font-size:12px;color:var(--muted);font-weight:650}
table.dt td.n{padding:6px 10px;color:var(--muted);font-size:12px;background:var(--surface2);text-align:right;width:44px}
table.dt td input{border:0;border-radius:0;background:transparent;padding:7px 12px;min-width:110px}
table.dt td input:focus{box-shadow:inset 0 0 0 2px var(--accent);background:var(--surface)}
.vtabs{display:flex;gap:4px;padding:3px;border-radius:11px;background:var(--surface2);border:1px solid var(--line)}
.labgrid{display:grid;grid-template-columns:1fr minmax(300px,360px);gap:18px;align-items:start}
.seg{display:grid;grid-template-columns:minmax(80px,120px) 1fr 80px;gap:10px;align-items:center;margin-bottom:8px}
.seg label{font-size:12.5px;color:var(--muted);font-weight:600}
input[type=range]{padding:0;accent-color:var(--accent);background:none;border:0}
canvas.lab{width:100%;height:auto;display:block;border-radius:12px;background:#ffffff;border:1px solid var(--line)}
table.lt{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:13px}
table.lt th,table.lt td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left}
table.lt th{color:var(--muted);font-size:12px}
.logwrap{overflow:auto;max-height:260px;margin-top:12px}
dialog{color:var(--ink);background:var(--surface);border:1px solid var(--line);border-radius:18px;width:min(460px,92vw);padding:20px;box-shadow:0 20px 60px #00000044}
dialog::backdrop{background:#101010aa;backdrop-filter:blur(3px)}
dialog[open]{animation:pop .22s cubic-bezier(.2,.8,.2,1) both}
dialog h3{margin:0 0 12px}
dialog .field{margin-bottom:12px}
@media(max-width:960px){.cols,.labgrid{grid-template-columns:1fr!important}.brand small{display:none}.top{gap:8px;padding:8px 10px;height:auto;flex-wrap:wrap}.menu{order:3;width:100%;overflow-x:auto;justify-content:flex-start;margin:0}.ico::after,.ico::before{display:none}.chip{display:none}}

/* palette: cream #ffffff, blue #8a8a8a, mauve #505050, dark #111111 */
:root,:root[data-theme=dark]{color-scheme:light;--bg:#ffffff;--surface:#fafafa;--surface2:#eaeaea;--ink:#111111;--muted:#505050;--line:#d7d7d7;--line2:#b7b7b7;--accent:#505050;--accent2:#111111;--soft:#e0e0e0;--err:#434343;--errbg:#e2e2e2;--shadow:0 10px 30px #1111111a;--top:#8a8a8a}
.panel-h{background:#8a8a8a;border-radius:15px 15px 0 0;color:#111111}
.panel-h h2 svg{color:#111111}
.top .brand small,.top .ico,.top .chip{color:#111111}
.top .ico:hover{background:#ffffff}
.top .ico.on{background:#505050;color:#ffffff}
.btn.primary,.btn.primary:hover,.ico.on,.brand .mark{color:#ffffff}
#theme{display:none}
.top{border-bottom:2px solid #505050}
.brand .mark{background:#111111;color:#ffffff;font:30px/1 "Times New Roman",Times,serif}
html{scroll-behavior:smooth}
button,.card,.metric,input,select,tr{transition:transform .22s cubic-bezier(.2,.8,.2,1),background-color .22s,border-color .22s,box-shadow .22s,color .22s,opacity .22s}
button:active{transform:scale(.94)}
.card:hover{border-color:#505050}
/* glass light that follows the cursor */
.menu{-webkit-backdrop-filter:blur(18px) saturate(180%);backdrop-filter:blur(18px) saturate(180%)}
.menu:hover,button:hover{background-image:radial-gradient(90px circle at var(--mx,50%) var(--my,50%),#ffffff55,#8a8a8a40 45%,transparent 75%)!important}
button:hover{box-shadow:inset 0 1px 0 #ffffff55,inset 0 0 0 1px #ffffff22}
.labgrid{grid-template-columns:minmax(0,1fr) 340px}
.labgrid .side{min-width:0;align-content:start}
.labbody{padding:14px 16px;overflow:auto}
canvas.lab{display:block;width:100%;border:1px solid var(--line2);border-radius:12px}
.lt{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
.lt th,.lt td{border:1px solid var(--line2);padding:8px 10px;text-align:left}
.lt th{background:var(--surface2)}
.labset .seg{display:grid;grid-template-columns:minmax(0,1fr) 84px;gap:4px 10px;margin:0 0 12px}
.labset .seg label{grid-column:1/-1}
.meter{height:6px;border-radius:99px;background:var(--accent);transition:width .2s}
.tips{margin-top:18px;padding:16px}.tips h2{margin:0;font-size:15px}.tips .ai{margin:12px 0 0}
.tiprow{display:flex;flex-wrap:wrap;gap:8px}.tiprow input{flex:1 1 240px;width:auto}
.code,.listing,pre{font:13px/1.6 ui-monospace,Menlo,monospace}
.listing div{white-space:pre-wrap;padding:0 8px;border-left:3px solid transparent;transition:background-color .2s}
.listing .now{background:var(--soft);border-left-color:var(--accent)}
pre{margin:0;white-space:pre-wrap;min-height:2em}
canvas.lab{background:#111111!important;border:1px solid var(--line2)}
#menu{display:none!important}
body:has(.hubpage) .tips{display:none}
#bottom{position:fixed;left:12px;right:12px;bottom:calc(12px + env(safe-area-inset-bottom,0px));z-index:50;max-width:560px;margin:auto;display:grid;grid-template-columns:repeat(5,1fr);padding:6px;border-radius:30px;isolation:isolate;
 background:#111111;-webkit-backdrop-filter:blur(22px) saturate(190%);backdrop-filter:blur(22px) saturate(190%);
 border:1px solid rgba(255,255,255,.2);box-shadow:inset 0 1px 1px rgba(255,255,255,.4),inset 0 -1px 1px rgba(255,255,255,.1),0 12px 32px rgba(0,0,0,.45)}
#bottom::before{content:'';position:absolute;z-index:-1;top:6px;bottom:6px;left:6px;width:calc((100% - 12px)/5);border-radius:24px;transform:translateX(calc(var(--i,0)*100%));transition:transform .45s cubic-bezier(.34,1.4,.5,1);
 background:linear-gradient(180deg,rgba(185,185,185,.25),rgba(185,185,185,.1)),#505050;box-shadow:inset 0 1px 1px rgba(255,255,255,.55),0 2px 10px rgba(0,0,0,.25)}
#bottom button{display:flex;flex-direction:column;align-items:center;gap:3px;padding:7px 2px;border:0;background:none;color:#ffffff;font:inherit;font-size:11px;white-space:nowrap;border-radius:24px;cursor:pointer;opacity:.72;transition:opacity .2s,transform .2s}
#bottom button:hover,#bottom button.on{opacity:1}
#bottom button:active{transform:scale(.93)}
#bottom button:focus-visible{outline:2px solid currentColor;outline-offset:-2px}
#bottom svg{width:21px;height:21px;fill:none;stroke:currentColor;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round}
body{padding-bottom:92px}
/* top bar: save left, wordmark centre, send right */
.top{display:grid;grid-template-columns:1fr auto 1fr;align-items:center;gap:8px;height:auto;min-height:76px;padding:8px 14px;flex-wrap:nowrap}
.left{display:flex;gap:6px;justify-self:start}.right{justify-self:end}
.left .btn,.right .btn{min-height:40px}
.brand{flex-direction:column;gap:0;justify-self:center}
.wordmark{width:150px;aspect-ratio:600/226;background:var(--ink);-webkit-mask:url(data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAlgAAADiCAYAAACSqLnmAABQB0lEQVR42u2ddZhc1fn4P7ub3WzcDZJASIIFC26luLu7FocC7bdAcYcWL1aguBWHIsVdigaCBo9ACHG3ze7vj/ed38zOjtxz59yZe3ffz/PcJ5Dszpx79D2vVpF8qoBafeoy/rsWqNZ/T1EDtAcW6wPQBCwBGrP+XAwsBBbozxiGYRiGYQQWTpJED316At2A7sByQH+gD9AX6Kd/9laBKwjzgXnAXP3vucAk4CdgnP45XX9mlj4zgWk2hQzDMAzDSJqAtRywAjAUGAgMBwYDy6hAVW4agF+Aifrn98B4FcK+A75FtF6GYRiGYZiAFRs6AtsDG6tANRgYgmij4swsYKwKWr+qoPUpMArRhBmGYRiGYQJWWekJ7ADsgmirlkbMgElmCWI+nKYC1ovAE8DnNuUMwzAMwwSsqL6zM7AWcCqwPqK5ah+BkLMEcVDPflLtKPRUe+yfJYj/1m/A88DDwCeIA/0Cm4aGYRiGYQJWWDoCw4BtgT8g/lSl0Eja4Xw24py+EDHR/Yz4SE1WwSYlyKR+pgmo1zZ1UOGuo/5dB/2zOzAA0ah1QqISO2T8e73+fXXI9s8GngMeR8yJ4/XvDMMwDMMwAasodcAWwG7AIQSP7MtmJvADEtE3Vf/8FvhG/5wb8XvUIBGKqSjFvqQd7nvo3/fXp4vjZ89SQetFxG/rS5uahmEYhmECVj72AXYCdkc0P668B3yAROj9BHylAlUc6U/aMX9poJcKXysAqyMasiCMBt4C3lGha55NU8MwDMMwAQskEvCPiH9VN8fffRt4DPFR+hGJzFuS0P7tiGi6lkbMjesBGwHrIhqxQsxWYesj4D7gfZuuhmEYhtE2GQTchSTlbAr4NCAaqlMQv6xerbh/6pCUE8sCWwOXqgC1APEpy9dHkxGt1vZAO5tmhmEYhtE26AYciTiYBxWsfkFMYFsgDuRtkSoVmPpr/72COLvPLSCMfgrsjfh8GYZhGIbRSlkLeNZBsPoMuBrRdhkt6QUcBtyP+J/NyNOPY4CTgNWsywzDMAyj9dAeOByYEFCweg84Gyl7YwSjDxIo8HfE6T1Xv44FLge2tO4yDMMwjGQzBPG1agggWH2LOLwPs24ruc/3BK5H0lRk9/NE4B5gU+sqwzAMw0geKwIfBhCsFgGXYRor39QDKyM+W//LI2jdp+NkGIZhGEYCWAdJm1BMsHoRWAmLeIuazips3YaU4cmMRJwKXImkiDAMwzAMI6bshGRTLyRcjQeOo3iOJ8M//YGLgS9UyE2NySTgZCTpqWEYhmEYMWJvJPFlIeHqKSSi0KgsPYA/I1rETEHrc+AoTKNlGIZhGLFgGwrnt5qFaEi6W1fFiq7AgcADSCb81Hi9DOxn3WMYhmEYlWN9Cqdh+BHYyrop9oLWpsAdWULxg0idRMMwDMMwyshySDLLfMLVW0gRYyMZdERqIL5E84jD0zCfOcMwDMMoC+2BfxcQrh5GihcbyaMdErDwMek8Zh8CmxGuZFEVUK1CWpV1r2EYhmHkPxCPAW7K82+PIJGCk637Ek01cCJwMLCmClpXICkfxmT8XA99uiFpIepVAO+BmB876d/VqMC2AJivf87WZz5ilpyDpI+YYt1vGIZhtDUBaw3gVXI7rT8CHI/kXDJaB51UoD4Gybb/JXCzCmADkESxg4GBFNZaNqggtVh/t04FsZT5cRGSMuI7YBTwvQpy7wLzbBgMwzCM1i5gPQXsmOPv/wscasJVq2Ik4pe1GrA9sGyRnx8PfAP8APykAtNCRDM1D9FaNejP1qqQ1U6FuK6IFmwZRGM2Eolu/AB4EzFJf2NDYhiGYbRGdiV3MtGvsdIrrYHlEE3Vw8BHSKHoBRTOb/Y2sDOS42x5oB/iMB+WGqA3MAJJAXI3MBeJSD1PhTHDMAzDaDXUAU/kOGDnYKkYkkh7RGO0EXAVYo6bgWicssd4PuJT9wSSVHYp/Z2Uye9c/byo5t0A4FrEX+t9pMySYRiGYbQKdtYDOLuu4F+saxJDL2AV4CBESzWdwglivwDuAnYAOuSZE1/pz7+OaLCiZCsk79rXwHAbTsMwDCPp1CJ17LIP4Tew0ipxpw+wBXAS8B+al8fJ9XyIJB09kGDmuKGIGa8Jyei/J9HmzdoGiTR8C3GWNwzDMIzEMgwYTUsNx97WNbGkAxKIcAnwLMWLcE9FNFVHqMDkSh0SPToDMTFeipgfo+JCxAF+VxtqwzAMI8nsQPN6dU2INqTWuiZWjAAuQzSLvxURqpoQ897JSMmjjh6+fwskQWkT8CRikoyCXsA0fU/DMAzDSCS1wEW0dHo2x/bKU6WC0eGID9REoLGIUNWA5JbahWiy7Q8lHQwxChgS0bt/hjjmW3Z4wzAMI5H0AF7MOqS/tG6pKF2RhK//QDQ5SyiurZqC5CrblOg1j/XADSrsTQQ2juA7HkVybQ226WAYhmEkkaX1cM48rI+xbqkIQ5E6gU9RXFOVesYD9wDrVaC9f0USjE7Fv7/UQ0ierqE2LQzDMIwksjotTUz9rVvKyvrAOUjyz6aAzySkXuTvK9z2oxEt21Qk07+vyL/RwLf48R0zDMMwjLKzS9bB/SnQxbqlLGwB3IrU5QsqWM0BrkZMgXFhLyR/1XQVuEqlLxKx+KZNEcMwDCOpHJZ1gF+LRQ9GzZbAM4j/UpPD8ziwAZI2IW7sqELWLOAPJX7WX5B0EH+1qWIYhmEkldOyDvF9rEsiob0KR68iWqigQlUDknF9J3JnW48TO6vQuEgF9zDUI6bSeYizv2EYhmEkksuyDvTfWZd4pSOwLvAIbtqqJuAHRJvTLkHvuwtS13AesIfj71YBZ+m7X2FTxzAMw0gyl2Qd6utYl3ihCtgMuIVgaRYyn5nAbSQ3gm4fxFT4C7C5w++tCXwH/Ah0tylkGIZhJJmjMg72RmAt65KSWQW4jsLFlvM9LwG7t4I+OAIxFY7R/ihGT+BlYDHiNG8JRg3DMIxEs1XWAW8CVnhqgXOREjWugtU04ERaV3HtE/Xd3qdw6o96pFZiE1J03IIsDMMwjMSzQtZBv651iTNViNblM8QpPYzWas1W2C/VSDb6VARkhzx9d5X+zH0qbBnJpb0KyNUB1kw7YGWiqQRgGG2ZOqCG4paAGsQdY2ugt3WbX9ohZpymjIEYYN3ixDDEj213nawuTAWuAf6GmMZaG43A+Ygv2a6Idu/0rMP4IuAUpMzP8cACm1KJpR54Wi9pbwAfIsliJ+n8rgf6IPUrVwM2UmHM/D4Nwx/bAY8h/qxv68V/HBK9Xo3kuVwaUa6siyQbvxJ4xbrOPwORqK+UNuWPmP9LEHogqQh+xl1j1YSka2grEZsjkWSqjaRL6nQjrbl6UvvTSDbHAnMd18Fp1m2G4Y0uerlxWYOfE8xP1ghBH71ppjr7CpKVFqASbAo8HFKwmo6kxujUxvpsD9Vi/IDk9LpZ++PONtgXrfWi9r7jWngfK4VkGD45zHENztWLkRERtTRP1fBvzA8mHx0RE9eEkMLVp7SOCMGwnIVosWYgaRzOIZ5Z6Q03qnVdNDqshfkqaBuG4U9Z4mpReRmzHkROZiThD1gG7VysiPiXuOa0yhRch7TxPrwgoz/+aVOqVa0N1439ZsQHzzAMP1yHe77F31u3Rc8gpLBuquM3si75/7QD9kSSZoYRrObq7b5DG+7DYcDzSEDFZCTS8gfEN8tINjVI/VKXNfE9sJ51nWF4Yx2a+1IHeW6ybisfZ2d0/D3WHQD0C3EryHx+RCI62iodgQN14c9FstP3BW7U/rkbMxEmnVVw0+o26F5jGIYf2iNRgy5n0wSgs3Vd+dgeSXbZhKQP6NbG+2NN4PUShKuXgJXacP+tDfyLdJTKwRn/tjKS4b0J2M2WXqJ50XFdfEjhpLOGYbixh57ZLuvwYOu28tINyUXUhER7HdOG+2IvJIdIGMFqCXADov1qi/RFClSP1/64QwWqbI5HCkL/ZMJ8YtnfcW0sMoHaMLzSH3G/cFmHT9K2XVYqxt6k6+e1xaRj9UjiyzA1BJuAhcBJtN20A3sgie2akHJBO5M/DL87kgusCYliNZJFHySBoWugh2EY/jhCz52ga3ASbSf/Yuxoh/hfpcKoj2xD794RKeeyOKRwNRPYkeIlQlojw4EngNnaF5cSzAy0F5JdeDIwwpZforgYt7QMM2lddTYNo9Isi3vd20uwPJcVpTsS5dMEjKZt+BH1Ja15CfN8R9srkl2FlFW6Tg/a+UhOlVUIXgmgirSf251YBYGksAbwjeMaOcm6zTC8ci7ueRhXtG6rPLuTLlp8K63bXjtSBcmwwtX/2uCkXQnxs5qjffAuEi0Yhq31M8YijvFGvKknXcA76PO2XmIMw/DDChn7b1D/xxOs2+Kjnbg5Y2AObaXvuT1SjLaUSMEV2tC8GAmcgTimNwEfA/+HaD1LIVVi5Vrapok1SWwK/OawRmboOjMMwx+P4p6x3RzbY0RfHZRUPqfWpqXZj/CFmpuQvCNtJTP7qsDVpFMrfAOcDCzv6fN3Ie0Yv6otvdjSDYlAclknt2L5dgzDJzuRtjAFeeZh1oFYsizwAq3Pfnso7nlDMp87gd5tYPzXAu4jrbH6FUmvMDQCYX4skuLiSFt2sWUv3JKKfov4axmG4YfOwHuO59XV1m3xZQDpZILfISn5k0o1cDSSVTyMYNWIZCFvzbUaOyHZ51/VflqC5LQ6BegZ0Xe2Q6LSmoDnMH+dONKVdPBL0OcC6zbD8MqZjpecn9qIMiDR9NKDLzVgWyXwHeoQs9a8kMJVA+KX1hqTYtYi9QIPJW0GnKU3pT8gjs1R83vt40ZgfVtyseN8x/XyMflzoBmG4c6KuOWeawD2tW5LBt2QPFGpOkZ7JqjtNUgExWzCa67uaIU3gX5I7q4rSCdXnQg8iCSdLafD+fCMzePPmLN7nBhGuoxW0I19B+s2w/BGe+Byx3PrUaKzOhgR0FUHeT7iw3QOyXBgPRj3SuOZz920rtI36wF/pXmJhY8Qk87mFdxAbshoS1dbbrHhQcf1cq91mWF4ZV3EBzboGvwF2Mi6LZlsjxRtbQJeQ3x24souSHmAsMLVo7QOzdXSiGboGSQqNPV+DyF5z4bFoI0nka7nONCWWSzYE7d8O78i2kjDMPwpNh52PLeuQtxijITSF/gb6TIYN8ZQEPkdMKUE4eo1pOZaEqlCfGD2QDRVP5MuAzQO0T6uBHSJUZt3zzjMd7clVnH6kA5wCfoca91mGF7ZGbe0DJ8Bg63bkk81ooYcjfgp/YRos+JgNlwN8ScKK1x9lMBJ2gGJ+twKqSk5Q99lMaLFewTYGDHHxbEszdqkS7DcZMur4gL6sbjVG3xZ559hGH7ogltZqkVIKh2jFdERuAz4Ugf5acSXp1Kb7UBKK3/zNckpPtxFhck9gdtobs75Bvgv4uDfPQHvMph0Tcj3bFlVlOUc19BsJGDCMAx/uNYbfNW6rPWyLHA26URob6g0Xc4EpQNIp5QI8/yCaHniTD9gW+CPiKYqs3TJGMQp/0/AygmbPx1IZwqfbMupYrRDAh5c1s1dWFoGw/DJirgFZ81DnOGNVs5g4DDgdR34z4FrkOi1KOkG3FKCcDUHOCimfTocSZJ6s95SZmS0eywSgXcoyc+cfX+GRqSbLaWKMBLxqwy6bsZhJY4MI4q90MVE/zfrsrZFP8QnK5UO4GfEfHgYkrzUJzVI4eGFhM91dYF+ThzogtScuhZ4Cyk7soDmmqqLgc2QmoD1rWTO3JEh7A61JVQRXnBYN4sRM4ZhGP7YE7e8jV8ikeJGG6ST3oqvVCFrGqL6fA04SoWtUgWEzbIEENfnASSjebmpRkxjXRH17rnAu9pHizLatwAYBZyuAlV3xJTT2riVtLp7pC2dsnMAbqU4RiNBE4Zh+KE3bm4uS5BoccOgWgWJ63Vz/g3RHn0AnAisDvTHLYfHQKReXljh6j3Kl9iys7Z3BKLdu1QFqsww3AYkAvJzxLdlb/xr/JIgYG1oy6WsdCNdKinoxr61dZtheD0fj3Y8vx7GMrbHkkpoQBqB9/WpRmrQ7aiC1Xk6UT5HHORHIU7n4/WZkePzugO3Ez4x5QREizYrgnftgTjdD9BbyUDEV2VNWvqs/ICkufhFBc9XkWSuUdIF0RzWqxZiMVLgeZ4+lSA1xu11zI3y8VckejAo9wEvWbcZhjcGI8FLQZmK5KCcZl1nAlYuYetVfeqQxKBrIFnFRwJH6EE7ToWuL1UgGqP/PxE4Ddgi5PfPRYrYji7xPXqp8DRIn74q+A3RA2s4zU2gTcAX+j5jECf1z/XvZke4cFfUvu0PLKXt7qyCVkfEDDkj6xmngu6oMgldjyC51b40AausrIuYB4PuCeMRn8VG6zrD8HYeH0vw6O9GveS8bl0XT6pi3LalVFhZWgWDTfTg7YwUJh6LZGnfAPHxCsM/kPIxDQV+pocKSylt1FIZT28VnHogmrde5M5mPx74WJ+vtd2/Iv5oMyPsw+UR7eAGKlgNIm1qnKV9OF2feYgvWE/9uSEZnzMOKa/zExLF+G7EYz8UMR3PtiVaFjojJvtDHH7neJ0LS6z7DMML66iw1CHgz48BtlSlgxEf+qLpNaoS1Ohu+nRVgWF3JBdUWJYA7+hB3hHRoNXq5O6k/12tf6aeOkSjVpdHOJ2FaMNGIxqpz/Xz56mwMKsMN/52iM/WMYjmrKe29yfgMcT0+i0SpbdAhcsG7Y/U+7bXPumJ1J08kHStwilIcMJZusCN5LM9UnMzaKDJy8D+OrcNw/DD66pICMJiJIH0LdZtsbmknqcKjfaIyXanJL/QsYR3ap+L+DpNRrQ3M1X4manPDH1S0Y4TEW3TGOBNPYyuAI5DHNVXQMxsHVSYqUSqh6UQc2mqsPV84CvgQhW02qsA5UqV/u5GwH+075qQdBgXEI+ySEZ4+iAmepe1s7d1m2F45XDc6g2+TrwtUG2FamAbcgfZ7ZrUlxqBOIWHEa6WIAk5uyNamTUQ/5MNEBXtaohJcihinuwe874YDpyswmCTCoNPA3uFFKiKsQNiIkz15z1Y/pUkcxRuueLusY3dMLzSF3EdccnYbilsKk8N4lYxI884JTYK/m7Ca69ubSWDuxTiB/O5vtdMfbfNy/Dd/ZHM8akb14uUtxyS4YchiC9g0LXzs23shuGdq3DTXl0c0eXZcGNXmpepy3x+0nMycexegnD1qQomSWcnmpt17qU0f7QwtEcy56dKOTxIMgpKG2nuwU17daZ1mWF45XeOl5xPkWAro7KsCHxfYJxOIIGJwLsgDtphhKsFKpwlmR5INvwp+k7fqRTdtULtqUZyJ6X69xhbd4lhO8RPzyVjeyfrNsPwRjfStVeDPodg2qs4nMOFMu2/TULdZi4lvPbqqoRPzJF6e0ller+FeGR374Bo0JoQdek6tv5iTzvdBFy0V7+3bjMMr+yIRAMGXYePqZLBqCwnFxijOSQ0CGh5JG9TGOHqI/39JNIBODhD2/AN8Qv/HKLtakLyKdXZGow1p9K8zmUQv0WrN2gY/uiHVDMJugZ/Q6LVjMoyAMk4kO8iekkSX6oGKQcQRriaj0QNJpGlgGsy3uVxJCVEHDlKD+2pNE9SasSLFZCKAS6O7cOs2wzDK/+HW+T7ddZlsaCQ3+qTJNQP+XdI3qowAtZTJNDZDCmX8GKGkHhmzAdvIGmz00lYKH8c6QBc7bh+/pLQ9WMYcWUl8of253p+sEtrLFgbidbPNUafIKmdEkdH4J8hhavZOpmTxkjgM32H8Uim7SRwkbb5RyqTbNUozPqk86UFeV5DEpEahuGPJ3DzfzzcuiwW3Ec6aj7zGQ+sleRDwUXaz3wuTeD7bkg6K+woJAlqUtiGdMjxcFuPsaIb8KzD2pmBlMMxDMMf+yER10HX4atI+TKjsqyN5LbKHp+pBC9vFDtqEKexMMLVdyTPHro9aRXkCyTPMb8L6Szvh9iajBUHOK6fB7FwcMPwfcn5CLfUQiOs22LBReS2kO2Y5JcaSv5MqYWeBpIXKrk36eiE+5DyCUnkcX2H22xNxoa+wASH9TMJWN26zTC8UY3Ubm3EzQJjEdmVpw/wUtbYzAIOSvJLVSGO3WG0V88BPRP0rrtnCJI3In5nSeUK0hmHjXjgGoF7tnWZYXhlDQpn/s5+vgCWsW6LBdvR3E1pHq3AL649biUEMtMyJEl7tSMSCt+kwknS8w2diGgQJ2CZv+PApuTP25LrGWXjZhhe6YLkkgu6BhcCR1u3xYIq0tVKmpDEsIe1hhfbi3Daq6cRW3dSDr+UEHkRrUMdvL8Kub8Cg2x9VpSOwPOO68cythuGX7YC5uKWWsgytseD3sAzGcJVqwn8eSOEcDWX5CQVHQ5M1nZfQuvJNbQLUi5gMuagWWlS2sSg6+dfmM+HYfikB/ABbhnbt7Vuiw2rIs7sC0loCZxcjCBd0NjleZlkmNj6Al9qm29uZYfa7ipgTQM2SlC7OyHlK5ZFojdXRDKYL0Uyw6SHAR87rJ1fkPxrcae9rp/UOK0ALAf0x6IejfjxZ8czzIKD4sVfEZ+rA8P8cly1JofgnmJhAXCnSppxF67uRhKgPgqcjpSYaS1003nVSLzTZFQj2fKH6DNSBftheutEN7xvEbPzY8A7+nfZLKvj+qveQBfk+c4u2ie9VKh+P6J3q9M1FFRgakBKcYyK6Vj10bEZjOSjWUsF4FQgy0IkLctTOlZvl6FNXUmHahfaX7vqfOqP+Fr+5HmcOyMOuI0Ffq6ztmEAkrfn+wj6YyDilD0B0V7PyyMcd81oyxhdM74YoML2WG3Dwjzrvquuw76If+I3RfovLEOAsxx+fhxwfkTztQOwns7BSfre+eZrN52v04GvPV+O1tc5Mkkv4vn2yW6Iea5K2zC/AvvOjoh16TkkOWyrELDqVfPhmgn8O+DhmAsf9brgtkESyJ2ok7g10VU3sRri6UewMrClHtgb6/+n+EQX0q8qJFXrhn0kcITeRu/JIRCfDWyNlLQYq5tH5gFTm7FhpLQvV0UoYI0EjnX4+Q+Ae2M4VpsAmwHr6H+n5tMEJE/cjzpONXpo76LvfSkSMLIkonZ1QsypKZPOLBVSU1Qh/m89VJjur23/i0cBqwq4UAXNX1XIWph1AWin8y7Vhh7AuREIWD2BK4HN9TAcp22ak9HWztqO3tqWVBF7XwJWN+By3Vs/1zZMyjqY67UPUutwkO7H30Y0T/7ueMm8QNvtmyrgFL3Mj9E5ODHr7Omg45jqm/7A3zwLWCfqXvlVRhtmZe2TqQtoH90n/0NloprXBW7XfXxyAWEwcWykk8xFrdoInJqAd9tfB+oH4lu0uVTO1vGYBewWkzbVIEET9+nmm53z6WIkFHdojktHLRKM8D/E7LlG1r9vRdqXLugzWgXRKGivNy6XjO37xWj+VAH7AI+osJrZ1hd0HNcgdyqTYSpYzQZOiHiOu7ov3Ivf6MwtQ7ThYRV0fHMw4gDs0pYL8OvOsVeINjxFdAFR+6pwF7QtLxGdK8IquEUSp9xtentsw/K4V2QZq20vN4OA9xBN+ENIqb5Wwxl683QZiFnEP3JwNZXaG/RW3lq5RcdkWgzes70etB/mWNyzgcuQYIMgmtydkCz7t5D2mWsP3BHioNs4wnc+LMQhEwcfwHZ6KL1Py4KqX6uw3ivA59SpcDZbb+G+WUFv/i59/AP+S0d95NiG8SqA+qYfbvmdmvTw8pnjqZtqZlzaMFEvR1EwgHTh+6BpGaIsifZfx76ZgmjkffKEYxsWAadV6DJ+L6IlXxFJr3FhazmcaxATjOuBdV3M36szUnqkATie1k1qMf9G5Zym+2g/T6BlFN0i1fAsj5tTdK0KI5MyhPlt9SB3mas3EF0gRmfcMrZPo/LlmDrpQfdBDg3EAsTp17Xg9LYqpF0Uwf70JO7a9f/z3I7TcIsObQL+FNH4/d2xHQuBozy34YIQY3Klakt9U404RrtkbL+M6Nx1DiRtOnaJJvbJ3ojlxqUN7+LuJuRj7M5CshGsq5e1R4GTW8vhPAIxn7gu2FVi/l5HalvvJzrTUBzomHFz+wXxXyonywLHkN/E/GOJh11KO9cd8ee433Gu/oSE/UbFTY7tOaeCc6UW8a16OE/bJgDHlaBV+RlxXvbJvribOd7x3IblEH9TlzZE5fQ/ArfCxU0qoPqM9hwW4pLzOdFlSV/DcXy+orkfqE96hzhPxxFMUxyUnoh7hWuy8I0rsCelXHhSF4DuiOn2WFoJu+CWkK0JeDbmQstgJHJnLBL91JpZFTHnpEwSvcv0vX2QzMfvU9jHYZ0Sv+cq/aweiEOvixZhYYRaBLQ9Ux3a8xni2FqpeXIV4kCaL5t8Keblbjr/fsOf68BSuJl9UiU11vfYb3UhhOg5SPSYb9rTsj5bEI2pT1NYO8QJ2qUNSxCfsSioR/x1XASJKH0FL8HdL+0Az234awgN2pUV2JPW0T3jRtK+kj31TGk1GqzjcDcPHkQ0ql5f3KEH8R9p/eyfcZv8ifJEqe4DvFhkjtyO+EWUys06lv0RJ1CXefqaalaiuqm6OLY36GWm3FQhkXSfFRGES9VID0V8bGZ4vNScipiXXcbct+/G5qRrlrq0IYr8YMfEoD8OLCCk53ueiHB+b+eo0XslwktoKiVDJbWLq+Hun/c50fhOFts/PwZez/runohv3/m0AtoD1zgOxuSYa4W21BvkWyS7gHNQLs4Ymw8i/q5hwL8p7HCccpT0peG8HzE7HRzi5r5zhH1xuOPGfiflT8i7rgrChW7UTwNLe/iu3VXQnwVs4emgGOs45h95epfMQ+ARxzZ8TDSmsGG4m56+wG8g0iDET8c1GGpYRPO7zrFPpqlAFgVddY279M1U/GpbOyK+0a4Kk70roDB5EjGNZpd264n43N7cGg7npfSW7zIYj5JONhg3qkjXMGrNUYMputE8UiSqSdkFUTsXS40wH/GZ8eUo2V839IeRvDku8/R+ossyvoLjxj6B8mbYr0Xy7xSrzPCqJy0jiK9cKlXIDh4ufjfgbobay3M/7oabSXoJUjasKoJ97WLcnLiXeBJ0szWhrtHmp0Q4z8/EPW1HVILE1iG0i2d7bs/6uJsG76O8heargatVCZJLuOyJaIwfIt5WskCsgrv6O85mt21VCHietsF6Gbf8RuAPnj+/g2oEPyNYmPFOEYznVERl7LJ5/epRcMh10FyIm2mwnOru5cnvxJ75/A/xVfTBiojjcCrH1+Ylft4GVD7nVX/SpbVcLp9R5LzaBHfT02341eCPxN309CbRmZ6G4ub/+BuSzDMKeuPuVP4+ftOIdMLdheIXJN9gORUgJ+glLN9Z1RNxNXg3h3YrcawTYkA2j+m71KoGZwnR5jeJE4dnHeSre/zsIYjzYZBb81j853CpUq1ZU4jnmAj7fH3cgkJGUb7Izl0zBJ1Cz6d6QPkSwm/NErRLmYf1uJuhotAQnufYht+IRmter1oG1/7wGeVdG0KjOAPJ8B4FdUgZLZf2RBmV5lr7cC6SOy+qsyDIsxj/KVWKsY2uk6vJn+C1J+L4Plkv94lmc8dBeZ74Rg+uqxvLK5RX5VkpuiFq1Mz8Rb4i1HYgXQMwSIhxFLeggXoDdhWuXiVaR3+XW+KCCDbSXLRDzDdBBL8f8ef3UYWYIudmXcJKKdd0kuN4L1JhyCcjcMvCvYRoorCqELOni1muQS8mPs3jW+KeGuLWiLR5ID5DMx3a8jrR+T+GSYL7H8/axYEhNJyf6O+Vi6FItPt/isgQPUin3Dg66Yf0oVQ2GZpPUhvzPrQC220AVqF5Lpq3Kd33qQapLRbUbPxbhLeMbXH3aZhNtL53rrfE54g+Y3tf0jX6ij3TgT08fvcFOQ66MSV83vAQB8Uo/PuEuqYh+I5ozE8dcc+W/obntlRTOBVLrucbxGwcBcs4XrzmEl32eBCzsGvwzWqe2/AvxzYspLwl1Trohf0jirtu9MiY89chGtxEUoNbNt4FxDc3RQ/dFH+OcGHHiWrVHGSOz3ElfuaqetNrdNi4oorI6YxEK7pqr/4eofaqv2p/XPLtRF37cjnSQR1BtCwnetJs9FLtaS4B+IESPvcu3M0cvgX8A3CrZ5e61EXBhbib5faM6OIal3IrJ+MWeHBthHvCPrinrPCdNmMbFdpc2vDvMishHkD8qjYI8LPdkejXVN7AYSSUOuB63Oz668f0XVbXzfZu2oZ5sAfNHU4bCO/nU43ktpnoeCuM8ga0Fm4RU6lcLlFVF6gmnVE+6HNxxHNgZYKbcZuAf3jYVLshOfAKFYbfP+Rn70zxqMeoNeo9HPs0lXQ5ioLBI3Azg0VxcC7luC9EXW5lDcQ/x0WTFlVKoa64+wp+jd9Ew3VImhVXDVofykMVcC4SMXiowx7zcUZ7tyChuBbN/ZTKZaEuNoj7aRv/QtvgCFom1OwRUot5Mm5lL2YTvV/Rs7irvKOMbt3C8aAZQ7QZ9VfFrfDwK5RWiqMXsCPFs6rPCzkPuzpo4lLPz577uBoJ+3cR7GeoIOSb+hBr4FckMMUXNXphdc2i/7sILzk3O2rSTo+wLWc7zpVF+Nf4H4O7b9zxZdRe7aVz4kLHveCtrItqOxJIB5o7SQdxzIuroHi7HrL7tgHhqgPp0jipJ4zppx6JInHZJBYiDsVRJsz8fQjt1SshD/Yg9AQed9xID4iwf1ZHHFRdBJG1S/i+7Rze/8kQ2osq3DOUL0HCvH06cq+Mu7/TBRGthYNxc7JPHZw+2Y7iee+yn6sinPebO+4L7xFdiohVcM/L9y/8OrYPztL0BHlepHw5LEfqpfRex9/rjATTpdr8A/HNu1mQTg63pCXEN3V9N8Q89DPlTeZYKY6heVTRbNxNtz2Be3D3cboNsZFHRZgQ/dlInqCoOAg3P4uH8Zs9O3tj/8BREAmbzX4wEk7tEiEVJoXLMjkuDMWexz33cSfcM2CPIpqM7cvinlPpNfyaKfsB/3VswxdEV5aqxlGYWEB0Zak64Z6y4jvPms72eh67phGJ0tk/e01/phdf13XakZZ5/BKZNLwz8ILDhD0gpu/RB/G/+pyW0RkjEMfnp5G8KZeUeJuvNF1oaRp6ELfUGQOzbgguEXG9In6/P+GeKfrGMmwULtqiqHwGBjus19QT9lK0nqMgl4pidRW+a4HLcDcN+s7Ftyluuc0WEF2utTNwKxY8T7W+PvkD7qanvYjO9OSaD+/hCNvye8e50qTt9+mXtgpinnZpwzWUp1RXd8Ta9Q3iyhBGeLyVllU5EpcZoCOi0g9aT2qdmL7HSNLOlYMzhMfbkUy/jVk3+umIaayG5PHXLAFksWpYgtIDd9+OJqQsTLeI32053Gut/Rxhu1IOmi7tuT6iedVRtYcubXmJcOH6m+Fe3aEx5AE7AvfSHld67uPOIYTJZ4km/cbauDuV/93z4bMi6TxEcSi3sjxuju1ziK6KQ5cQ2sXXPV9M6xBTn0sbyhWNV63zcTqS9DgMtcAVtLRSdCFhdFDJMGjkQfeYvsdOpEt/rKACVzGTQyNwZMKk4pVUS5edVLOvw3iHMQtOIvrUF7VI/i3XQ33/CNs0HDfT4NcRbmKnOvbNFGDDEN+zUYjbeZNq1lwPtRqdv66Cvu/kiK5ZuKMqGFyrl8JKRs5WIWkNXKt7bBLhvuC6Z50a4Z5wIu7uC77rYx7i2IYGogkAqkIsJ30Ql5NabdviEr+vhpZVFJYQ3xRRBVVxtzgsorhySMbN5TkVCIK80zOUL1zVx1hlCyALCZ5vph2iInY9OGfhP69OLrYMcXN/kmirCjzl2J6TImrHLo5anvmEK7A7mMLpF/I9MwmXsuMQ3DOUH+S5b4fgnhri9gjXQJPjOPsu/7KR45gsRhz9o2J7h/28CfiQ6KJ3B4bQ7N7vuQ1Lh1ijL3lWJAxAKn2cgbinvKIa3cv0vLjCgxbstDxjW0uCqEWiPoJGZMSVU0IcCqlbflL8sTbMsdF8heSpCcKFIfqnEQlFjjpEtjvuPmETiTYn2xG4RSy9HVE/DSNdzDvo8wzhom7uCrmO7sQ92/Iw3M1Qj0VwA38wxLwbHME4D8bN1y91cPqMrmqPu6l0FNGVW1kaMa+55ObbI6K2VCNmUJc94Vf81ftMcbOjADwXWNPTd3dArD4vFrkEnejhu/5E7pQo2yZJwKpC8kYFGainY/wern4ypUY9lZtutHRuXgz8X8DfPwx3x/HUwdk54nerRlS/rm27lOgcNo/ELcFjQ4SCuqsWbRKSjNGVlZBEwq7jMAb33Eu1Ksy5HFbTEV8cn+yLexbuKGqjdUY0764Z2zf23I4zHduwANg9onnfFffEvndHuF+djLuvoO+5sgPuju2+Iv+HA08QLPhiMqWb0P+Y58J/Nwlj14AD9UCM38HVPyXzSUKW2NNztPsjgiV9HYaYd1375R2iC7nOXrium8ZHRBMej2rFfnJsz3Ux0cymNI5hOAH38jDzEROOK8eHOKxO9Ny3SyM1+1yjJKMwSd8WYn1e77kNI0MI2A/iNw9ZJrvglhdtLNElON04RN+8hl+n/z4hhPBP8FOTciOaVw0J8jxSouLn5AIXulVJEBsG7LCbY/wOhxNOuFoU4aL0xRo5Dr4Ggjkwt8c9O3YqX8o2ZXi3Oppn7A2a6PS4iNrTkeBBH6lnHNE4tq+EuwntQ8KbKS91/K4liA+GK9vhVjXANZAjqNb0z7hn4fa9V6R8TRpDzDmfCStr9QLt6ugfla/T8o5zpBHJ1xZFwFI97tnsF+BXo12l2jDX+epjD98Odx/FlHA3vIR1cWaBsf5rkgSskQFvrpfH+B3WDilg/YT/quY+6aGHZna7bwhwkFapZm9BiH4p1wQ+G7eiralcXFGQ2sRco3OOj6AtqcoEriVK1ivhO8932MAbgX/inqZgCOLL6Rpk4TvJ4Fq4Fe1uQvLy+A4T3xHx03EVbH1Xq9g/hBb5uIgEmj6kC/0Gfb4CBkW0JxwbYv+8AnefxGKXrW8c23CHB23rpkganDBn61eEc1VAz7ZCF75nibYMmVeWQ2oMFuuws2P8Dj1xrybeBDxKfFNP1CABCA05hMIgm8naIQ6RUlW7rmpn1zIcUeZiWwd3U+orROPguynuEZVXU1qEzd4EK83SgCR27RxiPj8QYj7e6Flb0y5EO36OYN4Nxa2WZOb69NkfA3CvnPBiRPtmmDQVTUhAShSsh+RRdGnLl0iqIJ9azpsd2zCW0gtcr6hCUljXm/cIHoCVTV2Rd56BRNwmgqAJDE+L8TvU4p6CoJFoiwOXygE5DrxFqmUppr2qB/4RYlF8SXS+TZkMwi06KLPoZxTUAW86tmUq0UQs9QL+7diWHyg9T1lPikeQzdB9IIwj8fmEuwUP99y/h4bYJy7Dr69RLeFM9xM8C3r1uJuGp0R4uB2Ge9DBK0RnGnwnhBbZt0Z7L9wClBZ5UIYMQCJUm0p4HiV8MuDOAb7fd2b8SDkhQIddEPN3WB23cPbniW8ByfXJ7VR5K8EcJ0fibjdvQBK2lkMzdxHupsEviC5n2dUhNQkdImjLxrg7gJ+KnxQRI8htkk4FuawTUtA4LMQ7zcd/XrFBuJvkPsN/weB/ko4EdmnLufjNA7Qx7gWlr8Gv+SvFhrgHlyzWfT8KbgixJ7yA3yCI3rhbIT4o8VyrA/5WonA1ndKiS3vqpbGYX2Y5grC8sAvFfXWujPk7VOl7FDOtNCARHoNi+h5La/tyqVyDZMquUWHYdVFcR/T5rkAcL139wpYQLlotCPshuWJc89uMjKAtfQhmrs/eUJfz2IYeiPn2ZL0lHoAUHw5rltpYD07X7PCv47cUTRVSINo1oMK3RuI01TLMcJxz//O8Z3VGHJFdNdwjIpj3vZEUAK571pURaa8ODqFJm4bfepBVuGewn0fpaTO2DHEZyn7+WaJ2qV8ArV0DCYomXAlJGFfohW5JyLusgORv+hqpXzVRtUHfqso3zuVx6pDw61x5RbYO+BnL4e438HmZJutQ3J01m3SjiSI8fjgS9uvanr9H1D+uZrQG4KwYr8X+SJToRNxC7mdTug9JNkeEODTf8dyGPVRj9IujBncBEintE9cC20uIrgTNaSHW4I/4Nx9DeN+jGyK4+LlqFx8u8Tu7hNwPM2tA+sg2sHnA79s5KQJWDcX9sJ4mWVQj4b5rAysTfcJMH5yep+9dyp78yXFRzCU6J9HsOfZgiEX7G+Fq6gXR1Dyph66LqeaHiObS9o5CSEqjsFxM53I9cK+2cbSjQHGJ57Ysq+1wTeHiUyOxJuLC8FWItjzuuT821sPQVdiMwjSY0mgvcdDoLUbcWqLYEx53bEtqT+jusR1LBVB45PIJXbbE7w1j+Ug97yKuAD4IWnXkIqLLw+adP1BYjf81RpTky3Nyk6NQ6RqZ9DR+o5Ly8eeQC/cK/Jsu63QzmalaTpfDf68I+mZN1Wq4RDEuVi1EHKnScftMhSWX+m2jkcoFvuiE+C66zjufGvulgY8R/7Z/Os636fjVLvfHPWqwwbOwmWI50gksXS45rxA+Qi0f7XU9zQ9x0dnbYzs64F5suwkx6ZdimRmKexT1LKR81Qn4zVMX9Ax7IiKhPxL6Udj/4zeTgSJjvzw3yvsctSX9cPNvmgmsW4b321kXo2tOlc+JxlduR8QH5gPcggGewa9fUOq2+hrwH9yK2k7yvKn55C+I39UOjlrLBqSyhE92wq3sUSpaz1dZnq5IWoOxSASjq/bqDM/9cS7uzvX3RDBHqnXOp8x9LgLn/hG0Z28kges4RwH4QfwGHmyl7+iaEqHUvFDXB3zvHxFr12FIOpnunsdhWYKb8kfhN1t+5NxVZGIPxPBNvmrxT+EevXQAbiG9t5bh/VZCIgCfdDzoFiLmTt8M1MvCs3r7CrqZzsN/wkuQCMavVRhxKVVzV0zn896Iz9X2Ksi6+D3djt/6kkMRH7AZjgfWifjx02ynB/As7YsLHQ/vTzwfYFurxmgOwU1gM/BfsDgl6KVKyrjMkaci0FoM1X751FG4mQRs4Hlvekfni8s+vk+J83VZChcaX6ga3d8haXyiFGr+7LBGvsd/8t9IWY/8CTvne1aFGtLf35Lb3yFMsrqHcYt66RHx+9WrEPM+kjTVZdP4GP95TjoiZpp3EL8zl5D9GyLQXh2kh92mqmkJqlloJLqEq6WwkWqujsO9xMhY/PraddA5956jxuYdSvdlSQlX/0A0ysciWew/o3I+YAOBlxHzoMu8/0sE82RXvWy9hlv04HT8F7juiJik3nTcPxuRABNfAVM1iDvIV7hFEj9M6QFAJ+RZI4v1Iroc5Ykwr0GiZV1S9yTBt7oZTxaYUNdh+GJ4nsn0VQm3Ipfadf9HtNGUNcA5iPPlOo6bxhK98fukPaLanqCCwEW4mYw28NyeDVWTdmrGjT6oVmFUBMJeqQzTMU4lg92A4PXkFgPneW7PoXp4f+AwzvNV6PUhXJ2u73WO/p1rpNzNnjUFl+th+SRu/nDLeh6XZVSg+VqFJRet7Z0R7Al3Ia4I+zpq0t73rNnbTwWGqxz2gemUnruwltwBbnN1LZfTx2lb3CLg36Y8/sNeWafAAL9lcpG3Teb5HP37DeGzJHdC/AeCTMyJRJ+kbXe9pR6BRAq5hBxHEbF6smqL9tBDI6jfxxL854Drqwf/wxlaRBdH7KjqwIWlH+J4nKpPWIdbhvBPgcEe27M24r/omqX8WfwkHz5KNVBX6P/ny21XyM/Fp2P73ioQHE1ujXk+DdoxnudJSqM9Xt/vEgdhYhr+q0wcr5ecnXWsXCKvD/bYjhFIeoQ/6DoK2o77KT2KbuUcl9+FOjblvMRVIfUTXdbrA/h1KSgbDxdY+CubfFQSK5G7DMAnqlkJy1CC1687E7+OmbnecawecvV6Qwq6kS7Av/lrWxWu/qz/v6fDIv4Ov6kQqnRj+Dzrcx8iuGkiTgXKuyKh7feTNlX0IXjk4EL8hXeDJOO9XTWgLkED03We+BBmZiORYClckusuwm9ZsuUR0+Rmuu6D9sdr+M9gf6lqrFLFql3yTfl29t8UCXA5VrUgLsEuT3gUProhQRB/BLZwaMNkJPq4VHbOoUV8gPLX6N3AQUFQLitMZKyaZ8ItRlTfRjjWJHeI9JuUXvJhw4CbxHiiyUKeooPelr9QzUYX8pdfyWca8WnvXx0JP75RF2N7B21RA/7rH16qt/GVsv4+aJbx94lP9GAtUnPs6SzNz74O4/2qZ2H/AsTB3rVosA9twDa6Bv+ZcbOuU22ASwZ7n76Rz6hmZBmCJ/mdjf/EpgcgJrjzdLw3JL+/b/bzLX4DrEboBfAa/f9dHQVxnwlOL0Z8rzriVp/yZk/f/wdamoX7l3kfaYd7LeGmEhUSFecU8tdgq8JwZR1yJ4970dOC3ZVgUXo3R6i9qkEKFc9BHPhBHHUnENwM4NPXaZBuGM9kCAC9CV6zcjx+6w2eiJgXcvmX3RewTRdSHofTIJviQ4hTePcsDV1QM8cSxJzniwMR89ymBPf/Ss27Ug/wTREz+N00N1sM0DkYNG2Kr+zUVSps/kP/e3eH/ngTv+ah1RDfmnsz+sYlovIYj2dOP8T39ZmMefuYQ9+c6bFfdtfzdJAKNUsc5klfT3PkvCzBun8F9pKgyoHsCMJlkywQDNaFlv1ivyCp7A23CZRLHf4fxD/DB4dTvN7bYr2xRHXgpoo4H5fx9ycRPHHfdR6Fv66IT81omtdPW4bKRFDtgJiszsxzWAS9wcUhkreTHpYf5djoOxPcWfhO/EWKros4lPcltwk+ykNzE117d+UQfkfgFhHm8/C+S/ujXjV0QU30B3hsRw/EHP561t8Hdbb/BAmg8EF7nbdfkTazVzsc7l/iL/BgJR2TTfT/T3eYJ3/z1IaOeuFOfe7xFdhL6vVS7qq9upoEJRnNx7bkVuNeRkKdyyrAZqSzFWc+dwC9PH7PIQEErFEeN6ts9teD9Vaam1quDLhgpiBJ9nxtpDcifgrZQQPbB2zPLx430xV1c/43+UOqjw9wo1/osY/C0kXH+ANyOx3vSbC0CNMJl4okF3300Bmp89BFe/UNpUUibaPvkq/iQlB/v5n4Mz2NUEFitQytTVAh4gOPc6UnYj5OuQukqFOBK4iJ3ucl5yzt50wN8vIEKxvUiATI+BJsbqR5wtT3A47PVNWK+hqf1DhMIPrAp3wXAVfhaibir9YqOIOW1bXH09KHxGjJHrTMXj4LcWL1XUNpN4qbCO+J6D3XQ/IfvZZDKLmZ4D4wvm4k56jWLFdl+VMCtudET2PUFfEzequItnL9AJq+b6isg3s9kvH5fRUac3FdwP69zON4X6KHZj/cy8DsS3jz024quFye59+rCJ4O5CqPGqNbVGOaYg2H/tjJUzs66dr/kZZBK4NVMxUkTYQvofNA1c4dmPX3e+U433I9L+DPN+58mvsyd9bLYJDxOQ9/Wv6jMz73mgooTYboueEqYN1L6bm/YkMqSij7Jf+BX/+U1kQ9cDYtM0iP8XgLynVATymi/YgiaeAyqp35Glgl69/aEcw0Mc1jvxyvt82j8/x7kHDsn/ATEl6la+fLAJ/XIYDm5U38h6oHpU4P7g/1wM7HWwTzbfPle/UX0oV//4RbHbn/ED4T9MFI1O7ZBX6mVi81QW7kPjTLtSq4ZhdCPihgf3yOH9+rGr1ETiR36aM1CZYuwpfQuZNebE/O8W9BM4f7MpsejUSYZvbzWgTzn/2tyNpz1bz+TDrp7P4V2FNccrKlnnH4TUgcC/rQ0odoAQn34o+IQYjzb/aifRW/uW2y6U1hZ/KJ+C/Y2gHxw5mDlGvIpiMSZVZs0fzP0+1pf8RMen6Bn7kl4C3Rh2/QXbqBBU1tUiyS8Fkqo8av0XEcFWAOfx2gf//h6Ra+P+li4CsTPEoupUneIaTQ/Cc9nI4vouWsDXiI3OxJsDlWtWnZa+n/AvaJr9xOe+ll74Q8/bMxxQNNJngSJjbTtlyaR1N5IcVTyLzr6WKzje4JvXL8fRAz5Y2e5skqqlm8D4l4bdI2lJOzQwhXSwqMY+IZkmNRjCJhtYAiZiTib5AtiN5FeVL6FzrcvsSvWrUjEgGZchLONenbUzy/02LEbFcqO6iW7l8U9p0qFr4/E4kIK1WTcL1+lktpj52LtO0hJG9OOemi4zwq4CFTTMiZElKwyWZ9FZZT/igumfmbdJ64moA7IM61PxCsKHUtxUvBLMFPjcstkHxzuQ7gkwJqFX0ke90I0dxfWOAg3FS/r9hlolTW0u+5s8D+ez7Fo/cu9NCW4br35DJ5bk5x7fVC/Gj5U1Gtz+j8TFUY2LqMe8r+BE/RkV2HspZWzEha+hTdRvzKdpSbDogaPnuRfKe3ynLxrwKT8yOP39MNsYM3kd+5N6hAM43SnTY3R5LlPQksVeRni/kIZWZXDytcXajv5Rrx1wsxI8dFwBqst/e3ES12EIqlJHjGg7ZyZT00U7njVg+oAcg0M7hq3wdkaPGCJsJtR/Hs1KMoveTKOvo9+S5Q+xDMJ67UcVkXMWMVq3ywngqphYSJUn3BVtTL7rMU9n08mcImwinALiW2pb9euNYroFEqVmT6lQB7WzH6IWlVXskY6wP083ct056yPsG03Llq0/agDbBF1u1jAZUJ74wLK+riyc7GfD/lz3q/OYUTGPqguwpVTYhJq5hwfRXFnUdLYSs9XF8KeFAVCoduKFGbVoXUFvwZKRHkSjXNHU8raSJcV4Xy/+BWPuaxIgdnqYmKhwAPZmnBHnHYqBtw9+1ZGwngeAy3fFlVSJBQMXNpKYLNGkjureFFLsbFajCWGpW1tp4L/wjws0MpXPh6AqXlekvVeX2Z4r5tKc13vra8R2k5p3ro+bBbgZ/pQmH/2UZKT3jcB3FTeT1rPW+kwt0F+EuZUmhc3sJduHofv8ldEyFkfZ8l5e/ZxgSrdkgCvI9zaK2OrJBWr5b8URkPefj8zhkaoJcCbjwnU9jx+KgS2rOzbg7vIeHWQdi2iGZjkxLac6YeDkcR3k+gt26E+TaaYWWYR8eoJu0m3E3bfyK/T8vYEtvfV7WUmRe6rR036x8RP8mgHKRauSsIF9SzSZH2nFRCfyxP81xKhTQohYrofljiuKyh+86NBDO71gNvFGjPHSW0ZTUVrl4lWImrnhROb/NUiWfETQSr6fh+ES1aKQloU2b+d3JowTojmtkxEWuIBiOacFfh6rW2JlxlTuRMx/fJ+KnllQTWBf5Ly/pid1P59BUn55mo95X4uXVIKG+DCjQrOtxsCxVWDmse2VsPjXdxqxU4mPwmgdcIn/vqYt0Ij/FwE9yBdHRPtmP27yKcO3VIjquJqskLk0ZhUAGNQCk5llKlRC7O0G5U41aGqZHmSXCLcb3ucYeUMKaDyV8TcTHho7f66KVpt4B9V6hSwE2E920ZifjdXe84XwpFV4b1NVoTMbm+hps/2QcF2nJLCXP2JkRjG2TunErhZKthi5B3Q6wEb5LfVHqU7ok7RLSvrKRnhqtw9RD+EnEnkv5Zk3M65bPlVoL2iK9CpoNeA2JK2ZzSEhb6Yilyh0CX4jRaq7fKRsRZfj2H360Bni+wiLqHaM+Beut8Fffons7Ac3na8niItlQjPiczkCz5PnJn1SDOt7nauF+EF6Z3EfPmliVo4Kp0Q8+X6yysMPFfPezqsrRlQcutpA6qIOa4lRBTyjseLkwdgBvytGdGyEOtl2ryDnYYp20K9MvZId9tUyQh7xW4a+z3Jb/fXBht2tqIb88ruGkoQapg5AtACOPgXqdjfrGD4NqblkWXMy9+YYX79xFTabciGsXX9dzwnR19C9yie1NuR1fiL9FzoumKOFfPzZiUJ8VE2PBFb8TRMTtVxRjEiT1uKftzJc/7KOTh35t0qPlXhDOh7ZVn82jEzWm7Hgk5b9Q2DQrZP3uS24z1qOPndEfCnCdEdPvLVZT6BfxG7vZE/MXG0rxmYylsQG6z8PUhD86PEL+rzEN8aSRvU9BNezHF/Yw6qgbyOz0gfUUsbUJuM9QU3MPj11BB2NW03l+F1Fx94+oXV6Oat18JH2FXRcuI69TTJ0T//ogE3vQJ0ZYeOua5/PXOcfysfqp5uRY337pqpBpBrv54MeQaHI2YOINo0FIVCe73JNh0RvxJpzoKV19HqElLLFWI31GmKehfBDcjxZVlkQic13IIVpdTmcKYQYXef2a1+WfckzuuSrpw7weUluAtXz6goH04mLRz/XWUVmZogN7qstvypGPfvKSHxNoRjWMdkuIju50+/B1rdSN7XQXEP+LPyTWV8T273Y85fs7euqc8kCVU1iCaZJeN+34K+5Otpgf0t6pd8Uk9uYM9FuAWabonYgI7MmQ7UododjvOchTIL1KtxNEl9sv+ecZqFQft4LGI6fzSEi+6+9DS5SO11wRlLRWGrg2pYOhP7gg71wClw5EggmtwCxY4RS8it1GaY//6iLuMy/qcgPjw9cLIy0Y0Tyz5KRIGmrTEYCsg5odsp7wPENPNyIQIhy9m3cZucBiLw0mrdp8guBN5PoaRuyZjkOSGmyOOqwtVEPBhhvs9Yt7I1vIFiRI7SPvmOUoPsQ8iCF1Oc1PYr5RWk/B3KrjNVeFlvQja3ZeWxeK/CHg7HqDrbJrO2Wwt55q4ldj4DfGbzEV7pCzSGBUAo4r8HUruCKpTA/xud8TcNIrSTMQ1SCBGtnbxDoI58K+LmPvfw0/uLkine8l8Tgm4v92pGpKjPLSjc55LwXMBhZTDdf+4oERBbzta+l9+TrAUDUvpJfT7EoTwU1XIeg437WqVahIvI7f/aKG8g3fqHm8E3Az2UuGqSTfxx3TixJ219Kb5SdYkeAk4lORFMyxHc3+YaQE2ozV0wi/QQ/0s/JiNQEw042jpF5PP5NVFD5bJiC/Blh77plo3oczcZfOLbO7rqUAyHjGr9CzjWB6eJVSMR6Lpgvq+dNKxf1QFjjeRwtdR1h9bnuY+mvNUmMlHO9VIvK/7xrE5NAGdye/TlO+5PM+htx7imzgWcWSP2udjJVrmCfukiFB/gF70/oefEiFdcmjTplA40WQ/XYdfqZbBZ7mmfjoG2RaCfJqMOr38fqZCwCYe29JL13d2ceVCJqsN9Xz7SS9epWqB2+laz9Q0LgDOLfA79Yhp+0MVgNcpsQ0HIIEuUxFz55F5zr7uelE9A9H+j3NYk5MQ373NKH8NxFbBQCRL7IyMw/0p4ldeZ3kVIt7TSZWp8XkEceTsk+Bx6JO1oc7RRbN1xsTurO95f4ZW5396q/BdlHojWqa2eBXJeF6lzxDVYHyjN5wLiCb/Uy3iMJ+5mc3QzayntqUXkvTwPu2bd4m25FEhhqtwkfKvW6QCzLmImbJDxm2yt/b1YSowj9Gxf0Nvpr3L1OZBNNekpsw5/TIOzN/rGnxLhdzXyO9cvg6Fw+pz+XSskeNguELX+yOU15VhIC2DAN7NuDzUIolTT0TM2NORUjpLeWxDJ8SXMVOTlTITp+Z9ZxUerkbMph8iqQKiSD+zNOJjl9knb+m8SO0Jq2ubP1GB8DSiMSd1R8yCmRrjcaRT71Sp9uwAbfOvOk4+51A7JFjs56x9+xrdG1M/s4pqnD5GEreeiL9UC6nM86mL0XgkwGm0Kk9G6/48ieCBJg26tvdGLBptPUF5yVQhpoIzdLIs0edzxLF2KcpTQibz9tNNJ+mpegtalLX5v4v4FvRrRROgRrVzz6kAsUhvRfP0sJqtgswMPbD3JNpC3j1UgPpZ25ASFuZoO6bo4XevLvTqiPtniGp2pmZsFvN1PkzVTeR1FUwqHdDQTjenq1Xgm6ttTY3lXG13ajx/Q/yYbtY5UIn21yPpQ8bpvGvUNs/JmHuTkai9bQvcaFOpGlzSMlycJVjsoYfROMQ8XYk1nvId+o50JN1iHcPZOm6TVLOzFtEkgKxC/M6e18tvY8a4zNa/m6iH6aFl0O7VIVG432f1yVxtyxQds78RPrjFZY1to3vhDO2XJTo+c/TvJqvQuWuEGpjeSOTs5IxzaqG2YZrOke/1Ato3on5YHvEpm6BjUaxu42KdQzN17/ka8cfaQ4X3suw/rbJYYRHaI8U/d9UbQEot/iqiYv1QJ+5UfRo93NJ66tNdJ8o6qilJ3Y7n6Q3kZ93MHtLNtzUzGDENraFCZLX2wWe62X5b5oNmOyTiZYgeJOP1RvaobvTlZBASLTpSNX+T9DLwmh40cbzArIU4la6gbe6om++viNniDb15xoFa1QZugpiZqvTg/FTX3/dFfn9n3AIRRiNa2FnaTxfqHvAEEh02rsL9UYdojjdDzPkdde8bpW0cW6Z2DNe+XVX3y2m6DzyrbSn3nN5WtVcp/8ZvdI48rXt2OVkL0favrOfIXF1Pz+qZVQ66I/nO1lWlxHy9NL2u2rPFZWrHqtqGFRA/yU4qhM3PuJD+rMLYj7r+5lRqY2zLrIfYtdcARpBOFDkFUQGP1gFK3eim6813sUryS1Rg66CbUurP9npI99LPXVX/TDkpLkb8CL7Rg/xTvaV8iWEYcaYL4psV1BSzEEkXMxrxjTkG8Tu7WoUXwzBaKVXWBYCoC1dGtEuDVeBaBdFwZTo+p8xZi3TjXKK/2ylDis4mJUX/qDf5KSpUfa0CVqN1v2EkhnMQs3JQZiCa8Z31YnUV4os2xbrSMEzAaot0RuzOXfXphKgie+q/pQSqGtL+G5l/ziTtjzJTn1mIWtcwjGQyAjHJDHb8vSYkI/TtiObaMAzDyEE1oqmq06cd0Ts/G4ZR+cvoTRR3rs2OVnoecRFoZ11oGIZhGIbRnM0Rc79L3qvTiCbyzjAMwzAMI/F0JnepoELPu0QTsm4YhmEYhtEq2Il0TqQgzzzcavsZhmEYhmG0KbrSssh6sedhWtYtNAzDMAzDMBDH9OschavfgB2t6wzDMAzDMJrTBynLMga3qMEmpFakRRUbhmGhw4ZhGMoIpPbbwUipmPa45QqchGRot+TBhmEYhmG0aaqQenOXI3XvXkIc1HdGEgS7aK+usu40DMMwDKOtszNi0psEPAfsh9QT7Y7UG3QRrsYjpkXDMAzDMIw2yV7AC0jx9peRgu89Mv79VKTeqIuAdZh1q2EYhmEYbY06YBfgIxWs3gW2QtIwZLIy8KmjcPUGovUyDMMwDMNoE/QEtgc+BmYA7wDbkTvSrwY401G4WgBsat1sGIZhGEZboC+wK/AmUnT5RcQ0WIhVgXGOAtbttNSCGYZhGIZhtCq6AUeoQNWE+FodDNQW+b12wLW4O7avZ11uGIZhGEZrpRo4kXRZm/eA3YHeAX9/baSGYFDhqhH4O5ZU1DAMwzCMVsrRwGhgIfAjsAfQz/EznsNNe/UlYoY0DMMwDMNoNXRB8lb9gDiaTwSOBzqF+KzdgMUOwtUi4BgbAsMwDMMwWgudkXI2H6iw8w1wkf59GLrinpbheRsGwzAMwzBaC5sBd6mQMxEpTbNMiZ95OqIBCypcTQdWsaEwDMMwDCPprIRE+E1TIedepH5gqawMfI2b9upkGw7DMAzDMJJMR+B8YIwKN6OAbRH/Kx/8HYkGDCpcvYxlbDcMwzAMI6G0QxzYv1UBaA7wZ4KnXAjCxsAUB+FqLpIB3jAMwzAMI1FUAWshmqImYDbwEDDM8/fUA3fjlvPqChsewzAMwzCSRj/gNERT1IQkDN01ou/aFje/q1HACjZEhmEYhmEkiW2AZ1WY+RkpuNw5ou/qDHzmIFzNAXaxITIMwzAMIyl0By4DflVh5ilgg4i/83zctFfX2DAZhmEYhpEUNkPqBTYhJW5OA3pF/J2r4ebYPhopHm0YhmEYhhFreiCZ1xepEPMRsDri4B4l7YAnHYSrhcCaNlyGYRiGYcSd1YG3VID5DbgEaF+m7z4AmEHwqMEzgRobMsMwDMMw4sxOwAQVYN4Bti7jdw/Q7wyqvXoSvzm3DMMwDMMwvNIJOIN0+oVbgWXL+P11wAUOwtVXwHAbNsMwDMMw4soApG5gA+k6fl3K3IaRwNSAwtVUYF8bNsMwDMMw4spQ4EPS/lZbE70jezZdSefXCvJci/ldGYZhGIYRU7YmnQ7hPcS5vRIc4SBcvVoBAdAwDMMwDCMQuyHZz5sQ8+DgCrVjGWByQOHqW8rrF2YYhmEYhhGYXUlrri4AOlSoHTXAowGFq4nAFjZ0hmEYhmHEkR1Il7w5k8qa244FFgcQruYBR9rQGYZhGIYRR7YgbY47g8o6iq+NmPyCaK8uBGpt+AzDMAzDiBsbA7NUYDkHqK5gW9oBdwYUrv6tP28YhmEYhhErRgDTkDxXF1VYuKoCDkPK3BQTrl4G+tnwGYZhGIYRN/ohKRiagMsrLFwBrEIw0+AHwHI2fIZhGIZhxJHLVWB5BqiPQXuCJBQdTeVychmGYRiGYRRkV2A2Urw5Dtqg8wIIV98Bm9jQGYZhGIYRR1YERqnQslUM2rONCnvFcl3taENnGIZhGEYcqQNuQBzJz6Pydfv6Ap8WEa4mINnlDcMwDMMwYsnaKrS8CCxd4bZ0Ax4sIlyNA3axYTMMwzAMI65UAzcBM2MgtNQBZ1E4W/uPwLY2bIZhGIZhxJm+wFzgOaBLhduyPemah7meL4DNbMgMwzAMw4g7fwUWUPnafUOBsQWEqzeBkTZchmEYhmHEnXaIs/gXVLa8TDckl1U+4epJYCkbLsMwDMMwksDOSL3BMyrYhp7AC3kEqyXALUB7GyrDMAzDMJLCmcAMYHCFvr87cAe56wxOQYpMG4ZhGIZhJIq7kOjBqgp8d1fgWnJHDH6MZJU3DMMwDMNIHK8DX1fgezsiNQ8X5hCuHgGG2dAYhmEYhpFEqhFN0cNl/t464DJgUZZgNR+4iMqnijAMwzAMwwjNYOAb4Owyfmc34DZy57fa3IbEMAzDMIzWIGB9C/y5TN83CHgiS7CagUQJmtbKMAzDMIxWQT1SUPmKMnzXRsAbtEwcuo8Ng2EYhmEYrY3HEUf3KDkOqR+YEqymAqcDy1j3G4ZhGIbRGtkTmIjko/LNQOAhYF6GcPUAsIp1u2EYhmEYrZlq4DXgSo+f2QU4gXTR5oX6HetjGdkNwzAMw2gjrITUASzVH2ogsBfwlQpW0xDz487WxYZhGIZhtEW2Bd4FTgOWdvi93sBWwF+QVAtNSOqH24FdrFsNw2iNVFkXGIbhwIZIbcJuKmx9DHyPpFJYiGRf7wL0AVYGhuifvwNmA88BbwFvA6OsOw3DMAHLMAxD6APsiJgL10Syrc8DGpAM7PVAJxW4vgM+QNIv/Ijk1JprXWgYhglYhmEYuemGmP96A8sizvDTEMf1OSp0zVaBarF1l2EYbYn/B+5ffXeE4TjtAAAAAElFTkSuQmCC) center/contain no-repeat;mask:url(data:image/png;base64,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) center/contain no-repeat}
.brand small{display:block;font-size:10px}
/* liquid glass: bottom bar and the two home menus */
#bottom,.glass{background:linear-gradient(180deg,rgba(255,255,255,.22),rgba(255,255,255,.04)),rgba(56,56,56,.9);-webkit-backdrop-filter:blur(22px) saturate(190%);backdrop-filter:blur(22px) saturate(190%);border:1px solid rgba(255,255,255,.35);box-shadow:inset 0 1px 1px rgba(255,255,255,.5),inset 0 -1px 1px rgba(255,255,255,.15),0 12px 32px rgba(56,56,56,.35)}
.centre{min-height:calc(100vh - 260px);display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center}
.centre .head{justify-content:center}
.glass{display:grid;grid-template-columns:1fr 1fr;gap:4px;padding:8px;border-radius:40px;width:min(420px,100%)}
.glass button{display:flex;flex-direction:column;align-items:center;gap:6px;padding:16px 8px;border:0;border-radius:32px;background:transparent;color:#ffffff;font-weight:600}
.glass button:hover,.glass button:focus-visible{background:rgba(185,185,185,.3)}
.glass svg{width:28px;height:28px}
@media(max-width:600px){.top .chip{display:none}.wordmark{width:112px}.brand small{display:none}.left .btn,.right .btn{padding:6px 8px}}
/* mono + notion */
:root,:root[data-theme=dark]{--bg:#fff;--surface:#fff;--surface2:#f6f6f6;--ink:#111;--muted:#5f5f5f;--line:#e8e8e8;--line2:#cfcfcf;--accent:#111;--accent2:#333;--soft:#eee;--err:#111;--errbg:#eee;--shadow:none;--top:transparent}
.top{background:transparent!important;border:0!important;backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px)}
.panel-h{background:transparent;color:#111}
.card{border-radius:8px}.card:hover{border-color:var(--line2)}
.btn{border-radius:6px}.top .btn{background:transparent;border-color:transparent}.top .btn:hover{background:#eee}
.wrap{max-width:980px;padding:28px 40px 60px}
.head h1{font-size:34px}
#bottom,.glass{background:linear-gradient(180deg,rgba(255,255,255,.75),rgba(255,255,255,.35));border:1px solid rgba(0,0,0,.1);box-shadow:inset 0 1px 1px #fff,0 12px 32px rgba(0,0,0,.16)}
#bottom button,.glass button{color:#111}
#bottom::before{background:rgba(0,0,0,.08);box-shadow:inset 0 1px 1px #fff}
.glass button:hover,.glass button:focus-visible{background:rgba(0,0,0,.07)}
.people{display:block;width:min(520px,100%);height:auto;margin:28px auto 0;color:#111;pointer-events:none}
#side{display:none}
@media(min-width:961px){
body{padding-left:232px}
#side{display:flex;flex-direction:column;gap:2px;position:fixed;inset:0 auto 0 0;width:232px;padding:14px 8px;background:#f6f6f6;border-right:1px solid #e8e8e8;overflow:auto;z-index:25}
#side b{padding:6px 10px 12px}
#side button{border:0;background:none;text-align:left;border-radius:6px;padding:6px 10px;display:flex;gap:10px;align-items:center;color:#555}
#side button:hover,#side button.on{background:#e9e9e9;color:#111}
#side svg{width:18px;height:18px}
#bottom{left:244px}
}
/* icons, glass, dark */
.left .btn{border:1.5px solid var(--ink)!important}
#theme{display:grid!important}
:root[data-theme=dark]{color-scheme:dark;--bg:#111;--surface:#181818;--surface2:#222;--ink:#f2f2f2;--muted:#aaa;--line:#2c2c2c;--line2:#444;--accent:#f2f2f2;--accent2:#ccc;--soft:#2c2c2c;--err:#f2f2f2;--errbg:#2c2c2c}
.panel-h{color:var(--ink)}.panel-h h2 svg{color:var(--ink)}
.btn.primary,.btn.primary:hover,.ico.on,.top .ico.on{background:var(--ink);border-color:var(--ink);color:var(--bg)}
.top .ico,.top .chip,.top .brand small{color:var(--ink)}.top .btn:hover,.top .ico:hover{background:var(--soft)}
#side{background:var(--surface2);border-color:var(--line)}#side button{color:var(--muted)}#side button:hover,#side button.on{background:var(--soft);color:var(--ink)}
.tile,.pill.iconed{display:grid;place-items:center;color:var(--ink);border:1px solid var(--line2);background:linear-gradient(160deg,rgba(255,255,255,.75),rgba(255,255,255,.2));-webkit-backdrop-filter:blur(18px) saturate(180%);backdrop-filter:blur(18px) saturate(180%);box-shadow:inset 0 1px 1px #fff,0 6px 16px rgba(0,0,0,.12)}
.pill.iconed{width:48px;height:48px;padding:0;border-radius:15px}.pill.iconed.on{border:2px solid var(--ink)}
.tile{width:96px;height:96px;border-radius:28px}.tile svg{width:40px;height:40px}.pill.iconed svg{width:24px;height:24px}
.tiles{display:flex;flex-wrap:wrap;gap:16px;justify-content:center}
#bottom span{display:none}#bottom button{padding:11px 2px}
:root[data-theme=dark] .tile,:root[data-theme=dark] .pill.iconed,:root[data-theme=dark] #bottom,:root[data-theme=dark] .glass{background:linear-gradient(160deg,rgba(255,255,255,.18),rgba(255,255,255,.05));box-shadow:inset 0 1px 1px rgba(255,255,255,.3),0 8px 20px #000}
:root[data-theme=dark] #bottom button,:root[data-theme=dark] .glass button{color:#f2f2f2}
:root[data-theme=dark] #bottom::before{background:rgba(255,255,255,.16)}
:root{--series2:#666666;--series3:#707070}
/* dark mode fixes */
:root[data-theme=dark]{--series2:#9a9a9a;--series3:#c4c4c4}
:root[data-theme=dark] .people{color:var(--ink)}
:root[data-theme=dark] .btn.primary kbd{border-color:#00000066}
:root[data-theme=dark] [role=alert]{color:var(--err)!important}
.ico::after,.ico::before{display:none!important}
#tip{position:fixed;z-index:200;background:var(--ink);color:var(--bg);font-size:12px;font-weight:600;padding:5px 9px;border-radius:7px;white-space:nowrap;pointer-events:none}
#tip[hidden]{display:none}
.people{width:min(660px,100%)!important}
@media(min-width:961px){#bottom{display:none}body{padding-bottom:0}}
[dir=rtl] input,[dir=rtl] pre,svg{direction:ltr}
@media(min-width:961px){[dir=rtl] body{padding-left:0;padding-right:232px}[dir=rtl] #side{inset:0 0 0 auto}[dir=rtl] #side button{text-align:right}}
.xl{user-select:none;-webkit-user-select:none;outline:none}
.xl table.dt th{text-align:center;min-width:110px;cursor:pointer}.xl th small{display:block;font-size:10px}
.xl table.dt td.x{position:relative;height:31px;min-width:110px;padding:5px 9px;white-space:nowrap;cursor:cell}
.xl td.num{text-align:right}.xl td.xerr{font-weight:700}
.xl table.dt td.on{background:color-mix(in srgb,var(--accent) 14%,transparent)}.xl table.dt td.cur{box-shadow:inset 0 0 0 2px var(--accent)}
.xl th.on,.xl table.dt td.n.on{color:var(--ink);box-shadow:inset 0 -2px 0 var(--accent)}
.xl td.x>input,.xl td.x>select{position:absolute;inset:0;width:100%;height:100%;padding:4px 8px;border-radius:0;user-select:text;-webkit-user-select:text}
.xl-fill{position:absolute;right:0;bottom:0;width:8px;height:8px;background:var(--accent);cursor:crosshair;touch-action:none}
.xl-tools{display:flex;flex-wrap:wrap;gap:6px;padding:10px 12px}
.xl-formula{display:flex;gap:8px;align-items:center;padding:0 12px 10px}.xl-formula .xl-name{width:80px;flex:none}.xl-formula .xl-bar{flex:1;min-width:0}
.xl-status{padding:8px 12px;font-size:12px;color:var(--muted);text-align:right;white-space:pre}
</style>
<header class="top">
  <div class="left" id="left"></div>
  <div class="brand"><span class="wordmark" role="img" aria-label="Calcyulus"></span><small>by open based · v2</small></div>
  <nav class="menu" id="menu" aria-label="Main menu"></nav>
  <div class="right"><span class="chip" id="info"></span><button class="ico" id="histBtn" data-tip="Recent results" aria-label="Recent results" title="Recent results"></button><button class="ico" id="theme" data-tip="Toggle dark mode" aria-label="Toggle dark mode" title="Toggle dark mode"></button></div>
</header>
<div class="wrap" id="app"></div>
<dialog id="dlg"></dialog>
<input type="file" id="file" accept=".csv,.txt" hidden>
<style>
body,[dir=rtl] body{padding:0 0 128px}
#side,[dir=rtl] #side{display:flex;flex-direction:row;align-items:flex-end;justify-content:center;gap:min(10px,1vw);position:fixed;inset:auto auto 10px 50%;transform:translateX(-50%);width:max-content;height:auto;padding:0 min(40px,3vw) 14px;background:none;border:0;overflow:visible;z-index:60;direction:ltr}
#side b{display:none}
#side::before{content:'';position:absolute;z-index:-1;left:0;right:0;bottom:3px;height:40px;clip-path:polygon(5% 0,95% 0,100% 100%,0 100%);background:linear-gradient(180deg,rgba(150,150,150,.28),rgba(190,190,190,.55) 70%,rgba(255,255,255,.9) 92%,#8c8c8c 93%)}
#side::after{content:'';position:absolute;z-index:-1;left:0;right:0;bottom:0;height:3px;background:#6a6a6a;border-radius:0 0 4px 4px}
#side button,#side button:hover,#side button.on,[dir=rtl] #side button{box-shadow:none!important;transform:none;position:relative;display:block;padding:0;background:none!important;border:0;border-radius:12px;width:min(62px,11vw);flex:none;transition:width .12s;cursor:pointer;color:var(--ink)}
#side button svg{display:block;width:100%;height:auto;aspect-ratio:1;stroke:none;-webkit-box-reflect:below 0 linear-gradient(transparent 62%,rgba(0,0,0,.35))}
#side button span{position:absolute;left:50%;bottom:calc(100% + 8px);transform:translateX(-50%);background:var(--ink);color:var(--bg);font-size:12px;font-weight:600;padding:4px 10px;border-radius:12px;white-space:nowrap;opacity:0;pointer-events:none}
#side button:hover span,#side button:focus-visible span{opacity:1}
#side button.on::after{content:'';position:absolute;left:50%;bottom:-10px;width:6px;height:6px;margin-left:-3px;border-radius:50%;background:var(--ink)}
#toast{bottom:130px!important}
#bottom{display:none!important}
:root[data-theme=dark] #side::before{background:linear-gradient(180deg,rgba(255,255,255,.08),rgba(255,255,255,.2) 70%,rgba(255,255,255,.45) 92%,#555 93%)}
</style>
<script>
const $=id=>document.getElementById(id);
function el(tag,props,...kids){const e=Object.assign(document.createElement(tag),props);e.append(...kids);return e}
const NS='http://www.w3.org/2000/svg';
function svg(paths){const s=document.createElementNS(NS,'svg');s.setAttribute('viewBox','0 0 24 24');s.setAttribute('fill','none');s.setAttribute('stroke','currentColor');s.setAttribute('stroke-width','1.8');s.setAttribute('stroke-linecap','round');s.setAttribute('stroke-linejoin','round');s.setAttribute('aria-hidden','true');s.innerHTML=paths;return s}
const I={
 File:'<path d="M4 7a2 2 0 0 1 2-2h4l2 2h6a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2z"/>',
 Data:'<rect x="4" y="4" width="16" height="16" rx="2"/><path d="M4 10h16M4 15h16M10 4v16"/>',
 Analyze:'<path d="M4 20h16"/><rect x="6" y="11" width="3" height="6" rx=".8"/><rect x="11" y="6" width="3" height="11" rx=".8"/><rect x="16" y="9" width="3" height="8" rx=".8"/>',
 Graphs:'<path d="M4 4v16h16"/><path d="M7 15l4-5 3 3 5-7"/>',
 Energy:'<path d="M13 3L5 13h6l-1 8 8-11h-6z"/>',
 'Unit converter':'<path d="M4 8h14l-3-3M20 16H6l3 3"/>',
 Vector:'<path d="M4 20L18 6"/><path d="M12 6h6v6"/>',
 Pythagoras:'<path d="M5 19V6l14 13z"/><path d="M5 15h4v4"/>',
 Kinematics:'<path d="M3 19c4 0 5-12 9-12s5 12 9 12"/><circle cx="12" cy="7" r="1.6" fill="currentColor" stroke="none"/>',
 Lab:'<path d="M9 3h6M10 3v6l-5 9a2 2 0 0 0 1.8 3h10.4A2 2 0 0 0 19 18l-5-9V3"/><path d="M7.5 14h9"/>',
 Debugger:'<path d="M8 7l-5 5 5 5M16 7l5 5-5 5"/>',
 AI:'<path d="M12 3l1.8 4.7L18.5 9.5l-4.7 1.8L12 16l-1.8-4.7L5.5 9.5l4.7-1.8z"/><path d="M19 16l.8 2 2 .8-2 .8-.8 2-.8-2-2-.8 2-.8z"/>',
 sun:'<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M2 12h2M20 12h2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
 moon:'<path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z"/>',
 clock:'<circle cx="12" cy="12" r="8.5"/><path d="M12 7.5V12l3 2"/>',
 copy:'<rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V6a2 2 0 0 1 2-2h9"/>',
 play:'<path d="M8 5v14l11-7z"/>',
 open:'<path d="M12 16V4M7 9l5-5 5 5"/><path d="M4 16v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3"/>',
 save:'<path d="M12 4v12M7 11l5 5 5-5"/><path d="M4 16v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3"/>',
 plus:'<path d="M12 5v14M5 12h14"/>'
};
const store=(k,v)=>{try{if(v===undefined)return localStorage.getItem(k);localStorage.setItem(k,v)}catch(e){return null}};
let theme=store('pt-theme')||'light';
function applyTheme(){document.documentElement.dataset.theme=theme;$('theme').replaceChildren(svg(theme=='dark'?I.sun:I.moon))}
$('theme').onclick=()=>{theme=theme=='dark'?'light':'dark';store('pt-theme',theme);applyTheme()};
applyTheme();$('histBtn').append(svg(I.clock));

let list=[],names=['gender','method','pretest','posttest'],rows=[],view='calc',group='Kinematics',sub=3,dataTab='Data view',history=[],showHist=false;
const last={};
const info=()=>$('info').textContent=rows.length+' baris · '+names.length+' variabel';
const sample=()=>{names=['gender','method','pretest','posttest'];rows=[[1,1,60,72],[2,1,65,75],[1,1,58,70],[2,2,62,82],[1,2,70,88],[2,2,66,85],[1,3,61,68],[2,3,64,73]].map(r=>r.map(String));info();if(view=='data')render()};
function load(text){
  const lines=text.trim().split(/\r?\n/),d=lines[0].includes(';')?';':lines[0].includes('\t')?'\t':',';
  const cells=lines.map(l=>l.split(d).map(c=>c.trim().replace(/^"|"$/g,'')));
  names=cells.shift();rows=cells.map(l=>names.map((_,j)=>l[j]??''));types=[];undoS=[];redoS=[];genderize();dataTab='Data view';view='data';group='Data';render();toast('Loaded '+rows.length+' rows');
}
$('file').onchange=async e=>{if(e.target.files[0])load(await e.target.files[0].text());e.target.value=''};
// Gender: 1 = Laki-laki, 2 = Perempuan. Other codings are left as they are.
const SEX={'1':'1','l':'1','laki':'1','laki-laki':'1','laki laki':'1','pria':'1','cowok':'1','cowo':'1','cwo':'1','male':'1','m':'1','2':'2','p':'2','perempuan':'2','wanita':'2','cewek':'2','cewe':'2','cwe':'2','female':'2','f':'2'};
const sexKey=v=>String(v??'').trim().toLowerCase();
const isGender=j=>/^(gender|jenis[ _-]?kelamin|jk|sex|kelamin)$/i.test(String(names[j]).trim())&&rows.every(r=>sexKey(r[j])===''||SEX[sexKey(r[j])]);
function genderize(){names.forEach((_,j)=>{if(isGender(j))rows.forEach(r=>{const k=sexKey(r[j]);if(k)r[j]=SEX[k]})})}
function askFile(){
  const close=()=>wrap.remove();
  const yes=btn('Ya, buka file','open',()=>{close();$('file').click()},'primary');
  const no=btn('Belum, isi manual','plus',()=>{close();change(newData);render()});
  const wrap=el('div',{style:'position:fixed;inset:0;z-index:100;background:var(--bg);display:grid;place-items:center;padding:16px'},
    el('section',{className:'card',style:'width:min(420px,100%)'},el('div',{className:'panel-h'},el('h2',{textContent:'Apakah Anda sudah punya file datanya?'})),
      el('div',{className:'labbody'},el('p',{textContent:'File CSV atau TXT. Baris pertama berisi nama variabel.',style:'margin-bottom:12px'}),el('div',{className:'actions'},yes,no,btn('Pakai data yang ada','',close)))));
  wrap.onkeydown=e=>{if(e.key=='Escape')close()};
  document.body.append(wrap);yes.focus();
}
function newData(){types=[];names=Array.from({length:10},(_,i)=>'var'+(i+1));rows=Array.from({length:100},()=>names.map(()=>''));dataTab='Data view'}
function save(){const a=el('a',{href:URL.createObjectURL(new Blob([csv(true)])),download:'data.csv'});a.click()}
function toast(msg){let t=$('toast');if(!t){t=el('div',{id:'toast'});t.style.cssText='position:fixed;bottom:22px;left:50%;transform:translateX(-50%);background:var(--ink);color:var(--bg);padding:8px 14px;border-radius:10px;font-size:13px;z-index:50;transition:opacity .25s;pointer-events:none';document.body.append(t)}t.textContent=msg;t.style.opacity=1;clearTimeout(t._h);t._h=setTimeout(()=>t.style.opacity=0,1800)}

async function run(data){
  try{const r=await fetch('/run',{method:'POST',headers:{'Content-Type':'application/json','X-Calcyulus':'1'},body:JSON.stringify(data)});return(await r.json()).text}
  catch(e){return 'Error: the app is not running.'}
}
async function copy(text,btn){try{await navigator.clipboard.writeText(text)}catch(e){const t=el('textarea',{value:text});document.body.append(t);t.select();document.execCommand('copy');t.remove()}
  if(btn){const s=btn.lastChild,old=s.textContent;s.textContent='Copied';setTimeout(()=>s.textContent=old,1400)}}
const btn=(label,icon,fn,cls='')=>{const b=el('button',{className:'btn '+cls,type:'button',onclick:fn});if(icon)b.append(svg(I[icon]));b.append(el('span',{textContent:label}));return b};

// ---------- navigation ----------
const TRIAL=true; // false = tampilkan lagi debugger Python
const GROUPS=[['File','Berkas & data'],['Data','Lembar data'],['Analyze','Analisis (statistik)'],['Graphs','Grafik'],['Energy','Energi'],['Unit converter','Konversi satuan'],['Vector','Vektor'],['Pythagoras','Pythagoras & trigonometri'],['Kinematics','Kinematika'],['Lab','Laboratorium virtual'],['Debugger','Python debugger']];
const TR={Kinetic:'Kinetik',Potential:'Potensial',Mechanical:'Mekanik'};
const DESC={'Python debugger':'Run a small Python physics program one line at a time and watch the variables change.','File & data':'Open, save or start a new data set, and edit it in the data sheet.','Data sheet':'Edit your data and variable names. Analyses and graphs use this sheet.','Analyze (statistics)':'Descriptive statistics, correlation, reliability and hypothesis tests on your data sheet.',Graphs:'Explore your data sheet visually.',Energy:'Energi kinetik, potensial, dan mekanik. Satuan: massa kg, kecepatan m/s, tinggi m, energi joule (J). Asumsi: g = 10 m/s², tinggi diukur dari titik acuan Ep = 0.','Unit converter':'Convert length, mass, time, speed and area.',Vectors:'Sum, difference, magnitudes, dot and cross product, and the angle between two vectors.','Pythagoras & trigonometry':'Right triangles and trigonometric ratios.',Kinematics:'Uniform motion, acceleration, free fall and projectiles.','Virtual laboratory':'Interactive simulations with live readouts you can record.','AI physics assistant':'Ask a physics question to your local Ollama model.'};
function subsOf(g){
  if(g=='Graphs')return ['Histogram','Bar chart','Line chart','Scatter plot'].map(k=>({n:k,kind:'chart'}));
  if(g=='Lab')return labs.map((l,i)=>({n:l.name,kind:'lab',i}));
  if(g=='File'||g=='Data')return [];
  const cg=g=='Analyze'?'Statistics':g;
  return list.map((c,i)=>({c,i})).filter(x=>x.c.g==cg).map(({c,i})=>({n:c.n,kind:'calc',i,f:c.f}));
}
function go(g){group=g;sub=0;view=(g=='File'||g=='Data')?'data':'calc';if(g=='Home')view='home';if(g=='Lab')view='lab';if(g=='Debugger')view='debug';render(true);if(view=='data'&&!asked){asked=true;askFile()}}
// lima menu utama di bagian bawah
const HUBS={Akses:[],Data:['File','Data'],Analisis:['Analyze','Graphs'],Fisika:['Energy','Unit converter','Vector','Pythagoras','Kinematics'],'Lab virtual':['Lab']};
let hub='Akses';
function menus(){
  const ikon=['M3 11l9-8 9 8M5 10v10h14V10','M3 7V5h6l2 2h10v12H3z','M4 20V10M10 20V4M16 20v-7M2 20h20','M5 3h14v18H5zM8 7h8M8 12h1M12 12h1M16 12h0M8 16h1M12 16h1M16 16h0','M9 3h6M10 3v6L5 20h14L14 9V3M8 15h8'];
  const bar=el('nav',{id:'bottom'},...Object.keys(HUBS).map((h,i)=>{const b=el('button',{type:'button',onclick:()=>{hub=h;go(h=='Lab virtual'?'Lab':'Home')}});b.innerHTML='<svg viewBox="0 0 24 24" aria-hidden="true"><path d="'+ikon[i]+'"/></svg><span>'+h+'</span>';b.dataset.h=h;return b}));
  bar.setAttribute('aria-label','Menu utama');$('bottom')?.remove();document.body.append(bar);markNav();
}
function markNav(){const cur=group=='Home'?hub:Object.keys(HUBS).find(h=>HUBS[h].includes(group));
  const bar=$('bottom');if(bar)bar.style.setProperty('--i',Math.max(0,Object.keys(HUBS).indexOf(cur)));
  for(const b of bar?.children||[]){const on=b.dataset.h==cur;b.classList.toggle('on',on);b.setAttribute('aria-current',on?'page':'false')}
  $('histBtn').classList.toggle('on',showHist)}
$('histBtn').onclick=()=>{showHist=!showHist;render()};

const TIPS={Energy:'Mechanical energy stays constant without friction: Ep turns into Ek and back.',
 Kinematics:'List what is known (v, a, t, s) before choosing a formula. This app uses g = 10 m/s².',
 Vector:'Add vectors by components: x with x, y with y.',Pythagoras:'The hypotenuse is always the longest side.',
 Lab:'Change one setting at a time and record the data, so you can see its effect.',
 Debugger:'Step through the loop and watch how each variable changes with time.'};
const tipLog={};
function tipsCard(){
  const key=group,answer=el('div',{className:'ai',textContent:tipLog[key]||'',hidden:!tipLog[key]});
  const q=el('input',{placeholder:'Ask about this topic…'});
  const ask=async text=>{answer.hidden=false;answer.textContent='Thinking…';
    const a=await run({id:-1,args:['You are a physics study helper. Answer briefly, in the language of the question. Topic: '+key+'.\n'+text]});
    answer.textContent=tipLog[key]=a};
  const form=el('form',{className:'tiprow',onsubmit:e=>{e.preventDefault();if(q.value.trim())ask(q.value)}},q,el('button',{className:'btn',textContent:'Ask'}),
    el('button',{className:'btn',type:'button',textContent:'Explain latest result',onclick:()=>ask(history[0]?'Explain this result without inventing numbers:\n'+history[0].title+'\n'+history[0].text:'Give one study tip for this topic.')}));
  return el('section',{className:'card tips'},el('h2',{textContent:'Tips'}),el('p',{textContent:TIPS[key]||'Check units and data before trusting a result.'}),form,answer);
}

const SAMPLES={'Free fall':'g = 10\nh = 45\nt = 0\ny = h\nwhile y > 0:\n    t += 0.5\n    y = h - 0.5 * g * t**2\n    v = g * t\nprint("time", t, "speed", v)',
 'Accelerated motion':'v = 0\ns = 0\na = 2\nfor t in range(1, 6):\n    v = v + a\n    s = 0.5 * a * t**2\n    print(t, v, s)',
 'Energy':'m, g, h = 2, 10, 5\nfor y in [5, 4, 3, 2, 1, 0]:\n    ep = m * g * y\n    ek = m * g * h - ep\n    print(y, ep, ek)'};
let pyCode=SAMPLES['Free fall'];
function debugView(animate){
  const editor=el('textarea',{rows:12,value:pyCode,spellcheck:false,className:'code',oninput:e=>pyCode=e.target.value,
    onkeydown:e=>{if(e.key=='Tab'){e.preventDefault();editor.setRangeText('    ',editor.selectionStart,editor.selectionEnd,'end');pyCode=editor.value}}});
  const sample=el('select',{onchange:e=>{if(SAMPLES[e.target.value])editor.value=pyCode=SAMPLES[e.target.value]}},new Option('Choose an example…',''),...Object.keys(SAMPLES).map(k=>new Option(k)));
  const listing=el('div',{className:'listing'}),vars=el('table',{className:'lt'}),output=el('pre'),status=el('p');
  let data={steps:[]},lines=[],i=0;
  const draw=()=>{const st=data.steps[i];if(!st)return;
    status.textContent='Step '+(i+1)+' of '+data.steps.length+' · line '+st.line+(st.where=='<module>'?'':' in '+st.where+'()')+(data.error?' · '+data.error:'');
    listing.replaceChildren(...lines.map((l,n)=>el('div',{className:n+1==st.line?'now':'',textContent:(n+1)+'  '+l})));
    vars.replaceChildren(el('tr',{},el('th',{textContent:'Variable'}),el('th',{textContent:'Value'})),...Object.entries(st.vars).map(([k,v])=>el('tr',{},el('td',{textContent:k}),el('td',{textContent:v}))));
    output.textContent=i==data.steps.length-1?data.out:st.out};
  const go_=n=>{i=Math.max(0,Math.min(data.steps.length-1,n));draw()};
  const start=btn('Debug','play',async()=>{status.textContent='Running…';lines=editor.value.split('\n');listing.replaceChildren();vars.replaceChildren();output.textContent='';
    try{data=await(await fetch('/debug',{method:'POST',headers:{'Content-Type':'application/json','X-Calcyulus':'1'},body:JSON.stringify({code:editor.value})})).json()}
    catch(e){data={steps:[],error:'The app is not running.'}}
    i=0;if(data.steps.length)draw();else status.textContent=data.error||'No steps to show.'},'primary');
  const card=(title,...body)=>el('section',{className:'card'},el('div',{className:'panel-h'},el('h2',{textContent:title})),el('div',{className:'labbody'},...body));
  return el('div',{className:animate?'fade':''},header('Python debugger',DESC['Python debugger']),
    el('div',{className:'labgrid'},el('div',{className:'side'},card('Code',sample,editor,el('div',{className:'actions'},start,
      btn('First','',()=>go_(0)),btn('Back','',()=>go_(i-1)),btn('Next','',()=>go_(i+1)),btn('Last','',()=>go_(data.steps.length))),status,listing)),
    el('div',{className:'side'},card('Variables',vars),card('Output',output))));
}

let homeView;
const post=(url,body)=>fetch(url,{method:'POST',headers:{'Content-Type':'application/json','X-Calcyulus':'1'},body});
let profile=null,savedData=null,userIn=false,lastUse=Date.now();
const vaultText=()=>JSON.stringify({names,rows,types,history,profile});
let saving=Promise.resolve();
function saveVault(){
  return saving=saving.then(async()=>{
    if(!userIn)return true;
    const now=vaultText();if(now===savedData)return true;
    try{const r=await post('/vault',now);if(r.status==401){location.reload();return false}if(!r.ok)throw 0;savedData=now;return true}
    catch(e){toast('Data belum tersimpan');return false}
  });
}
async function openVault(){
  const r=await fetch('/vault'),j=await r.json();
  if(!r.ok)throw new Error(j.error);
  if(j.data){const d=JSON.parse(j.data);({names,rows,types,history}=d);profile=d.profile||null;types=types.map(t=>t||undefined)}
  else{types=[];history=[];profile=null;sample()}
  undoS=[];redoS=[];lastResult=null;savedData=j.data?vaultText():null;userIn=true;info();
}
async function signOut(){if(!await saveVault())return;userIn=false;await post('/logout');location.reload()}
setInterval(saveVault,1000);
for(const n of['pointerdown','keydown'])addEventListener(n,()=>lastUse=Date.now(),true);
setInterval(()=>{if(userIn&&Date.now()-lastUse>15*60e3)signOut()},10000);
addEventListener('beforeunload',e=>{if(userIn&&vaultText()!==savedData){saveVault();e.preventDefault();e.returnValue=''}});
function showLogin(){
  const nama=el('input',{type:'text',id:'lname',autocomplete:'username'}),sandi=el('input',{type:'password',id:'lpass',autocomplete:'current-password'}),pesan=el('p',{role:'alert',style:'color:var(--muted);min-height:22px'});
  let busy=false,registering=false;
  const lahir=el('input',{type:'date',id:'lbirth',min:'1900-01-01',max:new Date().toLocaleDateString('en-CA')});
  const gender=el('select',{id:'lgender'},new Option('Pilih gender',''),new Option('Laki-laki','1'),new Option('Perempuan','2'));
  const region=el('input',{type:'text',id:'lregion',maxLength:80,placeholder:'Provinsi atau negara'});
  region.setAttribute('list','regions');
  const regions=el('datalist',{id:'regions'},...'Aceh,Sumatera Utara,Sumatera Barat,Riau,Kepulauan Riau,Jambi,Sumatera Selatan,Kepulauan Bangka Belitung,Bengkulu,Lampung,DKI Jakarta,Jawa Barat,Banten,Jawa Tengah,DI Yogyakarta,Jawa Timur,Bali,Nusa Tenggara Barat,Nusa Tenggara Timur,Kalimantan Barat,Kalimantan Tengah,Kalimantan Selatan,Kalimantan Timur,Kalimantan Utara,Sulawesi Utara,Gorontalo,Sulawesi Tengah,Sulawesi Barat,Sulawesi Selatan,Sulawesi Tenggara,Maluku,Maluku Utara,Papua,Papua Barat,Papua Barat Daya,Papua Selatan,Papua Tengah,Papua Pegunungan,Luar Indonesia'.split(',').map(v=>new Option(v,v)));
  const field=(label,box)=>el('div',{className:'field'},el('label',{textContent:label,htmlFor:box.id}),box);
  const extra=el('div',{hidden:true,style:'display:none;gap:12px'},field('Tanggal lahir',lahir),field('Gender',gender),field('Wilayah (region)',region),regions);
  const send=async url=>{
    if(busy)return;
    if(registering&&(!lahir.value||!lahir.validity.valid||!gender.value||!region.value.trim())){pesan.textContent='Lengkapi tanggal lahir, gender, dan wilayah dengan benar.';return}
    busy=true;pesan.textContent='Memeriksa…';
    try{
      const r=await post(url,JSON.stringify({name:nama.value.trim(),password:sandi.value})),j=await r.json();
      if(!r.ok){pesan.textContent=j.error;sandi.value='';sandi.focus();return}
      await openVault();if(registering){profile={birthDate:lahir.value,gender:gender.value,region:region.value.trim()};await saveVault()}sandi.value='';wrap.remove();hub='Akses';go('Home');
    }catch(e){pesan.textContent=e.message||'Tidak bisa terhubung ke aplikasi.'}
    finally{busy=false}
  };
  const ok=btn('Masuk','',()=>{},'primary');ok.type='submit';
  const alt=btn('Daftar','',()=>setMode(!registering));
  const setMode=on=>{registering=on;extra.hidden=!on;extra.style.display=on?'grid':'none';pesan.textContent='';ok.querySelector('span').textContent=on?'Buat akun':'Masuk';alt.querySelector('span').textContent=on?'Sudah punya akun':'Daftar';sandi.autocomplete=on?'new-password':'current-password'};
  const form=el('form',{style:'display:grid;gap:12px',onsubmit:e=>{e.preventDefault();send(registering?'/register':'/login')}},
    el('div',{className:'field'},el('label',{textContent:'Nama pengguna',htmlFor:'lname'}),nama),el('div',{className:'field'},el('label',{textContent:'Kata sandi'  ,htmlFor:'lpass'}),sandi),extra,pesan,
    el('div',{className:'actions'},ok,alt));
  const wrap=el('div',{style:'position:fixed;inset:0;z-index:100;background:var(--bg);display:grid;place-items:center;padding:16px'},
    el('section',{className:'card',style:'width:min(420px,100%)'},el('div',{className:'panel-h'},el('h2',{textContent:'Masuk ke Calcyulus'})),el('div',{className:'labbody'},form,el('p',{textContent:'Belum punya akun? Tekan Daftar. Kata sandi minimal 8 karakter. Kata sandi yang lupa tidak bisa dipulihkan.',style:'margin-top:12px;color:var(--muted);font-size:12.5px'}))));
  wrap.style.alignContent='center';wrap.style.overflow='auto';wrap.prepend(scene(1));document.body.append(wrap);nama.focus();
}
function render(animate){
  info();markNav();
  const node=view=='home'?homeView(animate):view=='data'?dataView(animate):view=='lab'?labView(animate):view=='debug'?debugView(animate):calcView(animate);
  node.append(tipsCard());$('app').replaceChildren(node);
}
function header(title,desc){return el('div',{className:'head'},el('div',{},el('h1',{textContent:title}),el('p',{textContent:desc||''})))}
function historyCard(){
  const ul=el('ul',{className:'hist'});
  if(!history.length)ul.append(el('li',{},el('b',{textContent:'Belum ada hasil'}),el('span',{textContent:'Hitungan terbaru muncul di sini.'})));
  for(const h of history){const li=el('li');li.append(el('b',{textContent:h.title}),el('small',{textContent:h.time}),el('span',{textContent:h.text.trim().replace(/\n/g,'  ·  '),title:h.text}));ul.append(li)}
  const clear=el('button',{className:'btn sm',textContent:'Hapus',onclick:()=>{history=[];render()}});
  return el('section',{className:'card fade'},el('div',{className:'panel-h'},el('h2',{},svg(I.clock),'Hasil terbaru'),clear),ul);
}

// ---------- result rendering ----------
function parse(text){
  const lines=text.trim().split('\n').filter(Boolean),kv=[];let ok=lines.length>0;
  for(const l of lines){const i=l.indexOf(' = ');if(i<0){ok=false;break}kv.push([l.slice(0,i),l.slice(i+3)])}
  return {lines,kv,ok};
}
const tick=v=>{if(Math.abs(v)<1e-9)return '0';return fmt(String(+v.toPrecision(4)))};
const fmt=v=>{const n=Number(v);if(!isFinite(n)||String(v).trim()==='')return v;if(Math.abs(n)>=1e6||(Math.abs(n)<1e-4&&n!==0))return n.toExponential(4);return String(+n.toPrecision(6))};
function metricCard(title,text,opts={}){
  const card=el('section',{className:'card pop'});
  const copyB=btn('Salin','copy',()=>copy(title+'\n'+text,copyB),'sm');
  card.append(el('div',{className:'panel-h'},el('h2',{textContent:title}),el('div',{className:'actions'},copyB)));
  if(text.startsWith('Error')){card.append(el('div',{className:'err',textContent:text}));return card}
  const p=parse(text);
  if(p.ok){
    const grid=el('div',{className:'metrics'});
    for(const [k,v] of p.kv){const m=el('div',{className:'metric',title:k+' = '+v});const pc=v.match(/^(\S+)\s+\((.+)\)$/);
      m.append(el('div',{className:'k',textContent:k}),el('div',{className:'v'+(/sig/i.test(k)?' sig':''),textContent:fmt(pc?pc[1]:v)}));
      if(pc)m.append(el('div',{className:'x',textContent:pc[2]}));
      if(/sig/i.test(k)&&isFinite(+v))m.append(el('div',{className:'x',textContent:+v<.05?'p < .05 · significant':'p ≥ .05 · not significant'}));
      grid.append(m)}
    card.append(grid);
    const v=visualize(opts.kind,opts.name,opts.args,p.kv);if(v){const box=el('div',{className:'viz'},v);if(group=='Vector'){box.style.paddingTop='8px';card.insertBefore(box,grid)}else card.append(box)}
    card.append(el('details',{className:'raw'},el('summary',{textContent:'Raw output'}),el('pre',{textContent:text})));
  }else card.append(el('pre',{className:'pre',textContent:text,style:'padding:16px'}));
  
  return card;
}
const S=(tag,attrs)=>{const e=document.createElementNS(NS,tag);for(const k in attrs)e.setAttribute(k,attrs[k]);return e};
function chartSVG(series,o={}){
  const W=640,H=300,L=52,B=36,T=16,R=16,s=S('svg',{viewBox:'0 0 '+W+' '+H,role:'img'});
  const xs=series.flatMap(q=>q.xs),ys=series.flatMap(q=>q.ys);
  let x0=o.cat?-.5:Math.min(...xs),x1=o.cat?xs.length-.5:Math.max(...xs),y0=Math.min(0,...ys),y1=Math.max(...ys);
  if(y0<0&&y0>-1e-3*Math.max(1,y1-Math.min(...ys)))y0=0;
  if(o.dot){y0=Math.min(...ys)}
  if(x1==x0)x1=x0+1;if(y1==y0)y1=y0+1;const px=(x1-x0)*.05,py=(y1-y0)*.08;if(!o.cat){x0-=px;x1+=px}if(o.dot){y0-=py}y1+=py;
  const X=v=>L+(v-x0)/(x1-x0)*(W-L-R),Y=v=>T+(1-(v-y0)/(y1-y0))*(H-T-B);
  for(let i=0;i<=4;i++){const v=y0+(y1-y0)*i/4,y=Y(v);s.append(S('line',{x1:L,x2:W-R,y1:y,y2:y,stroke:'currentColor',opacity:.12}),Object.assign(S('text',{x:L-6,y:y+4,'text-anchor':'end'}),{textContent:tick(v)}))}
  const yb=Y(Math.max(y0,Math.min(y1,0)));
  s.append(S('line',{x1:L,x2:W-R,y1:yb,y2:yb,stroke:'currentColor',opacity:.35}));
  for(const q of series){
    if(q.type=='bar'){const bw=(W-L-R)/q.ys.length*.68;q.ys.forEach((v,i)=>{const x=X(i),a=Y(Math.max(0,v)),b=Y(Math.min(0,v));s.append(S('rect',{x:x-bw/2,y:a,width:bw,height:Math.max(1,b-a),rx:4,fill:q.color||'var(--accent)',opacity:.88}));
      if(o.labels&&q.ys.length<=16)s.append(Object.assign(S('text',{x,y:H-B+16,'text-anchor':'middle'}),{textContent:o.labels[i]}))})}
    if(q.type=='line')s.append(S('polyline',{fill:'none',stroke:q.color||'var(--accent)','stroke-width':2.4,'stroke-linejoin':'round',points:q.xs.map((x,i)=>X(x)+','+Y(q.ys[i])).join(' ')}));
    if(q.type=='dot')q.xs.forEach((x,i)=>s.append(S('circle',{cx:X(x),cy:Y(q.ys[i]),r:4.5,fill:q.color||'var(--accent)',opacity:.75})));
  }
  if(!o.cat){const fx=Math.min(...xs),tx=Math.max(...xs);s.append(Object.assign(S('text',{x:L,y:H-B+16}),{textContent:tick(fx)}),Object.assign(S('text',{x:W-R,y:H-B+16,'text-anchor':'end'}),{textContent:tick(tx)}))}
  if(o.xlab)s.append(Object.assign(S('text',{x:(L+W-R)/2,y:H-4,'text-anchor':'middle'}),{textContent:o.xlab}));
  return s;
}
const numCSV=cols=>{const rowsL=csv().split('\n').slice(1).map(l=>l.split(','));return rowsL.map(r=>cols.map(c=>r[c-1])).filter(p=>p.every(v=>v!==''&&v!=null&&isFinite(v))).map(p=>p.map(Number))};
// draws every Vector calculator; z goes down-left (oblique view)
function vectorPic(name,args,val){
  const V3=t=>{const a=String(t).split(',').map(Number);return a.length==3&&a.every(isFinite)?a:null};
  const add=(a,b)=>a.map((v,i)=>v+b[i]),O=[0,0,0],C1='var(--accent)',C2='var(--series2)',C3='var(--series3)';
  const kv=(...k)=>k.map(val);let v=[],dash=[];
  const A=V3(args[0]),B=V3(args[1]),to=(n,p,c,from=O)=>v.push([n,from,add(from,p),c]);
  if(name=='A and B'&&A&&B){to('A',A,C1);to('B',B,C2);to('A + B',add(A,B),C3);dash=[[A,add(A,B)],[B,add(A,B)]]}
  else if(name=='From magnitude and angle')to('V',kv('x','y','z'),C1);
  else if(name=='Magnitude and direction'&&A)to('A',A,C1);
  else if(name=='Scale'&&A){to('kA',kv('kA x','kA y','kA z'),C2);to('A',A,C1)}
  else if(name=='Resultant of many'){let at=O;String(args[0]).split(';').map(V3).filter(Boolean).forEach((p,i)=>{to('V'+(i+1),p,i%2?C2:C3,at);at=add(at,p)});to('R',at,C1)}
  else if(name=='Projection'&&A&&B){const p=kv('Parallel x','Parallel y','Parallel z');to('B',B,C2);to('A',A,C1);to('proj',p,C3);to('perp',kv('Perpendicular x','Perpendicular y','Perpendicular z'),C3,p)}
  else if(name=='Area and relations'&&A&&B){to('A',A,C1);to('B',B,C2);dash=[[A,add(A,B)],[B,add(A,B)]]}
  else if(name=='Distance and midpoint'&&A&&B){to('A',A,C1);to('B',B,C2);v.push(['AB',A,B,C3])}
  else if(name=='Triple product'){const c=V3(args[2]);if(A&&B&&c){to('A',A,C1);to('B',B,C2);to('C',c,C3)}}
  if(!v.length||!v.every(q=>q[2].every(isFinite)))return null;
  const flat=v.every(q=>q[1][2]==0&&q[2][2]==0);
  const draw=(title,P,names,grid)=>{
    const W=640,H=360,pts=[O,...v.flatMap(q=>[q[1],q[2]]),...dash.flat()].map(P),xs=pts.map(p=>p[0]),ys=pts.map(p=>p[1]);
    const x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys),sc=Math.min(480/((x1-x0)||1),260/((y1-y0)||1));
    const cx=(x0+x1)/2,cy=(y0+y1)/2,X=x=>W/2+(x-cx)*sc,Y=y=>H/2-(y-cy)*sc,Q=p=>{const [x,y]=P(p);return[X(x),Y(y)]};
    const s=S('svg',{viewBox:'0 0 '+W+' '+H,role:'img','aria-label':title,style:'margin-top:8px'}),defs=S('defs',{});s.append(defs);
    const ln=(x1,y1,x2,y2,attrs)=>s.append(S('line',{x1,y1,x2,y2,...attrs}));
    const text=(t,x,y,style,anchor='start')=>s.append(Object.assign(S('text',{x,y,style,'text-anchor':anchor}),{textContent:t}));
    const seg=(a,b,attrs)=>ln(...Q(a),...Q(b),attrs);
    const [ox,oy]=Q(O),muted='fill:var(--muted)';
    if(grid){
      const q=45/sc,p=10**Math.floor(Math.log10(q)),d=p*(q/p<=1?1:q/p<=2?2:q/p<=5?5:10),num=n=>String(+n.toPrecision(6));
      const ax=Math.min(Math.max(ox,34),W-12),ay=Math.min(Math.max(oy,14),H-18),line={stroke:'currentColor',opacity:.12};
      for(let i=Math.ceil((cx-W/2/sc)/d);i*d<=cx+W/2/sc;i++){ln(X(i*d),0,X(i*d),H,line);if(i)text(num(i*d),X(i*d),ay+13,muted,'middle')}
      for(let i=Math.ceil((cy-H/2/sc)/d);i*d<=cy+H/2/sc;i++){ln(0,Y(i*d),W,Y(i*d),line);if(i)text(num(i*d),ax-4,Y(i*d)+4,muted,'end')}
      ln(0,oy,W,oy,{stroke:'currentColor',opacity:.55});ln(ox,0,ox,H,{stroke:'currentColor',opacity:.55});
      text('0',ox-5,oy+13,muted,'end');text(names[0],W-6,ay-6,muted,'end');text(names[1],ax+7,12,muted);
    }else [[names[0],1,0],[names[1],0,-1],['z',-.82,.57]].forEach(([n,dx,dy])=>{ln(ox,oy,ox+dx*90,oy+dy*90,{stroke:'currentColor',opacity:.3});text(n,ox+dx*100-3,oy+dy*100+4,muted)});
    dash.forEach(([a,b])=>seg(a,b,{stroke:'currentColor',opacity:.4,'stroke-dasharray':'5 5'}));
    v.forEach(([n,a,b,c],i)=>{const id='vp'+i+Math.random().toString(36).slice(2,7),mk=S('marker',{id,viewBox:'0 0 10 10',refX:9,refY:5,markerWidth:6,markerHeight:6,orient:'auto'});
      mk.append(S('path',{d:'M0 0L10 5L0 10z',style:'fill:'+c}));defs.append(mk);
      const [x1,y1]=Q(a),[x2,y2]=Q(b);if(Math.hypot(x2-x1,y2-y1)<1)return;
      seg(a,b,{style:'stroke:'+c,'stroke-width':2.6,'marker-end':'url(#'+id+')'});
      const end=P(b).map(t=>+t.toFixed(2));text(grid?n+' ('+end.join(', ')+')':n,x2+(x2>W-120?-8:8),y2-7,'fill:'+c+';font-weight:700;font-size:12px',x2>W-120?'end':'start')});
    return el('div',{},el('p',{textContent:title,style:'margin:8px 0 0;font-weight:600'}),s);
  };
  if(flat)return draw('Diagram Kartesius (bidang x–y)',p=>[p[0],p[1]],['x','y'],true);
  return el('div',{},draw('Gambar 3D (miring)',p=>[p[0]-.5*p[2],p[1]-.35*p[2]],['x','y'],false),
    draw('Diagram Kartesius x–y (tampak depan)',p=>[p[0],p[1]],['x','y'],true),
    draw('Diagram Kartesius x–z',p=>[p[0],p[2]],['x','z'],true));
}
function visualize(kind,name,args,kv){
  const val=k=>{const f=kv.find(r=>r[0]==k);return f?+f[1]:NaN};
  try{
    if(kind!='calc')return null;
    if(name=='Mechanical')return chartSVG([{type:'bar',xs:[0,1,2],ys:[val('Ek (J)'),val('Ep (J)'),val('Em (J)')]}],{cat:true,labels:['Kinetic','Potential','Mechanical']});
    if(name=='Frequencies'){const ks=kv.map(r=>r[0].replace('Value ','')),ys=kv.map(r=>+r[1].split(' ')[0]);return chartSVG([{type:'bar',xs:ks.map((_,i)=>i),ys}],{cat:true,labels:ks})}
    if(name=='Descriptive'){const p=numCSV([args[1]]).map(r=>r[0]);if(p.length<2)return null;const lo=Math.min(...p),hi=Math.max(...p),w=(hi-lo)/8||1,c=Array(8).fill(0);for(const v of p)c[Math.min(7,Math.floor((v-lo)/w))]++;return chartSVG([{type:'bar',xs:c.map((_,i)=>i),ys:c}],{cat:true,labels:c.map((_,i)=>fmt(String(+(lo+i*w).toPrecision(4)))),xlab:'Distribution of '+names[args[1]-1]})}
    if(name.startsWith('Correlation')){const p=numCSV([args[1],args[2]]);if(p.length<2)return null;const x=p.map(r=>r[0]),y=p.map(r=>r[1]),m=val('Slope'),b=val('Intercept'),x0=Math.min(...x),x1=Math.max(...x);
      return chartSVG([{type:'dot',xs:x,ys:y},{type:'line',xs:[x0,x1],ys:[m*x0+b,m*x1+b],color:'var(--series2)'}],{dot:true,xlab:names[args[1]-1]+'  vs  '+names[args[2]-1]})}
    const pic=vectorPic(name,args,val);if(pic)return pic;
    if(name=='Projectile'){const v=+args[0],r=+args[1]*Math.PI/180,T=val('Flight time (s)'),xs=[],ys=[];if(!(T>0))return null;for(let i=0;i<=60;i++){const t=T*i/60;xs.push(v*Math.cos(r)*t);ys.push(v*Math.sin(r)*t-5*t*t)}return chartSVG([{type:'line',xs,ys}],{xlab:'Horizontal distance (m) · height (m)'})}
    if(name=='Uniform acceleration'){const v=+args[0],a=+args[1],Tt=Math.max(0,+args[2]),xs=[],ys=[];for(let i=0;i<=40;i++){const t=Tt*i/40;xs.push(t);ys.push(v+a*t)}return chartSVG([{type:'line',xs,ys}],{xlab:'Time (s) · velocity (m/s)'})}
    if(name=='Hypotenuse'){const a=+args[0],b=+args[1];if(!(a>0&&b>0))return null;const s=S('svg',{viewBox:'0 0 640 300'}),sc=Math.min(380/b,190/a),x=140,y=240,A=a*sc,B=b*sc;
      s.append(S('path',{d:'M'+x+' '+y+'V'+(y-A)+'L'+(x+B)+' '+y+'z',fill:'var(--soft)',stroke:'var(--accent)','stroke-width':2.5,'stroke-linejoin':'round'}),S('path',{d:'M'+x+' '+(y-14)+'h14v14',fill:'none',stroke:'var(--accent)','stroke-width':1.5}));
      [['a = '+fmt(String(a)),x-14,y-A/2,'end'],['b = '+fmt(String(b)),x+B/2,y+22,'middle'],['c = '+fmt(String(val('c'))),x+B/2+16,y-A/2-8,'start']].forEach(([t,px,py,an])=>s.append(Object.assign(S('text',{x:px,y:py,'text-anchor':an,style:'font-size:14px;font-weight:600;fill:var(--ink)'}),{textContent:t})));return s}
  }catch(e){}
  return null;
}

// ---------- calculator workspace ----------
let resultHost=null,lastResult=null;
function fieldFor(f,key,idx){
  const wrap=el('div',{className:'field'});let box,get=()=>box.value;
  const m=f.match(/^From \((.*)\)/);const units=m?m[1].split(', '):null;
  if(f.startsWith('*CSV')){wrap.append(el('div',{className:'note',textContent:'Uses the current data sheet: '+rows.length+' rows × '+names.length+' variables. Edit it under the Data icon.'}));return {wrap,get:()=>csv()}}
  let label=f;
  if(/column/i.test(f)){
    const multi=f.startsWith('Item');
    box=el('select',{multiple:multi},...names.map((n,i)=>new Option((i+1)+' · '+n,i+1)));
    if(multi){get=()=>[...box.selectedOptions].map(o=>o.value).join(',');[...box.options].slice(0,3).forEach(o=>o.selected=true)}
    label=multi?(f.includes('predictors')?'Predictors':'Items')+' (Ctrl/⌘-click to pick several)':f.replace(' number','').replace(/^(.)/,c=>c.toUpperCase());
  }else if(units){box=el('select',{},...units.map(u=>new Option(u)));fieldFor.units=units;label='From'}
  else if(f=='To'){box=el('select',{},...(fieldFor.units||[]).map(u=>new Option(u)));if(box.options[1])box.selectedIndex=1}
  else if(f[0]=='*'){box=el('textarea',{placeholder:'Type your question…'});label=f.slice(1)}
  else {const u=f.match(/\(([^)]+)\)/);box=el('input',{type:'text',inputmode:f.includes('x,y,z')?'text':'decimal',placeholder:f.includes('x,y,z')?'contoh: 3, 4, 0':'Masukkan angka',autocomplete:'off'});label=u?f.replace(/\s*\([^)]+\)/,'')+' ('+u[1]+')':f}
  const saved=last[key]&&last[key][idx];
  if(saved!=null&&saved!==''){if(box.multiple){[...box.options].forEach(o=>o.selected=saved.split(',').includes(o.value))}else box.value=saved}
  const id='f'+idx;box.id=id;
  wrap.append(el('label',{htmlFor:id,textContent:label}),box);
  return {wrap,get,box};
}
function calcView(animate){
  const subs=subsOf(group);if(sub>=subs.length)sub=0;const cur=subs[sub]||{n:group};
  const label=GROUPS.find(g=>g[0]==group)[1];
  const root=el('div',{className:animate?'fade':''},header(label,DESC[label]));
  if(HUBS.Fisika.includes(group))root.append(el('nav',{className:'actions',ariaLabel:'Menu Fisika',style:'margin-bottom:16px'},
    ...HUBS.Fisika.map(g=>btn(GROUPS.find(x=>x[0]==g)[1],'',()=>{hub='Fisika';go(g)},g==group?'primary':''))));
  const cols=el('div',{className:'cols'});
  const left=el('section',{className:'card'});
  const pills=el('div',{className:'pills',role:'tablist'});
  subs.forEach((s,i)=>pills.append(el('button',{className:'pill'+(i==sub?' on':''),textContent:TR[s.n]||s.n,role:'tab',onclick:()=>{sub=i;render()}})));
  left.append(el('div',{className:'panel-h'},el('h2',{},svg(I[group]||I.Analyze),TR[cur.n]||cur.n)));
  if(subs.length>1)left.append(pills);
  const form=el('form',{className:'form'});
  const key=group+'/'+cur.n,fields=cur.kind=='calc'?cur.f:cur.kind=='chart'?(cur.n=='Scatter plot'?['X column','Y column']:['Column number']):cur.kind=='ai'?['*Your question']:[];
  const fs=fields.map((f,i)=>fieldFor(f,key,i));fs.forEach(f=>form.append(f.wrap));
  const goBtn=btn(cur.kind=='chart'?'Draw chart':cur.kind=='ai'?'Ask AI':'Hitung','play',()=>compute(cur,fs,key),'primary');goBtn.type='submit';
  if(cur.kind!='ai')goBtn.append(el('kbd',{textContent:'Enter'}));
  form.onsubmit=e=>{e.preventDefault();compute(cur,fs,key)};
  form.append(el('div',{className:'actions'},goBtn,btn('Bersihkan','',()=>{delete last[key];fs.forEach(f=>{if(!f.box)return;if(f.box.multiple)[...f.box.options].forEach(o=>o.selected=false);else if(f.box.tagName=='SELECT')f.box.selectedIndex=0;else f.box.value=''})})));
  left.append(form);
  const right=el('div',{className:'side'});resultHost=el('div',{className:'results'});
  if(lastResult&&lastResult.key==key)resultHost.append(lastResult.node());else resultHost.append(el('section',{className:'card empty'},svg(I[group]||I.Analyze),el('div',{textContent:cur.kind=='ai'?'Write a question and press Ask AI.':'Isi data lalu tekan Enter. Hasil muncul di sini.'})));
  right.append(resultHost);if(showHist)right.append(historyCard());
  cols.append(left,right);root.append(cols);
  setTimeout(()=>{const b=fs.find(f=>f.box);if(b&&innerWidth>960)b.box.focus({preventScroll:true})},0);
  return root;
}
async function compute(cur,fs,key){
  const args=fs.map(f=>f.get());last[key]=args;
  const title=cur.kind=='chart'?cur.n+': '+args.map(i=>names[i-1]).join(' and '):cur.n;
  let node;
  if(cur.kind=='chart'){node=()=>chartResult(cur.n,args,title);const t=chartText(cur.n,args);if(!t.startsWith('Error'))addHistory(title,t)}
  else{
    resultHost.replaceChildren(el('section',{className:'card empty'},el('div',{textContent:cur.kind=='ai'?'Asking the AI…':'Calculating…'})));
    const text=await run({id:cur.kind=='ai'?-1:cur.i,args});
    node=()=>metricCard(title,text,{kind:cur.kind,name:cur.n,args,ai:cur.kind!='ai'});
    if(!text.startsWith('Error'))addHistory(title,text);
  }
  lastResult={key,node};if(resultHost&&resultHost.isConnected)resultHost.replaceChildren(node());
}
function addHistory(title,text){history.unshift({title,text,time:new Date().toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'})});history=history.slice(0,30)}
function chartData(kind,a){
  const E=evaluator();let pts=rows.map((_,i)=>names.map((_,j)=>E.show(i,j))).map(r=>a.map(i=>r[i-1])).filter(p=>p.every(v=>v!==''&&v!=null&&v!==undefined&&isFinite(v))).map(p=>p.map(Number));
  if(!pts.length)return null;
  let x=pts.map(p=>p[0]),y=pts.map(p=>p[1]),labels;
  if(kind=='Histogram'||kind=='Bar chart'){
    const lo=Math.min(...x),hi=Math.max(...x),n=kind=='Histogram'?8:0,w=(hi-lo)/8||1,c=new Map();
    if(n)for(let i=0;i<n;i++)c.set(+(lo+i*w).toFixed(2),0);
    for(const v of x){const k=n?+(lo+Math.min(n-1,Math.floor((v-lo)/w))*w).toFixed(2):v;c.set(k,(c.get(k)||0)+1)}
    const e=[...c].sort((p,q)=>p[0]-q[0]);labels=e.map(p=>p[0]);y=e.map(p=>p[1]);
  }else if(kind=='Line chart'){y=x;x=y.map((_,i)=>i+1)}
  return {x,y,labels};
}
function chartText(kind,a){const d=chartData(kind,a);if(!d)return 'Error: No numeric data in that variable.';return d.labels?d.labels.map((l,i)=>l+' = '+d.y[i]).join('\n'):'Points = '+d.x.length+'\nMin = '+Math.min(...d.y)+'\nMax = '+Math.max(...d.y)+(kind=='Scatter plot'?'\nX min = '+Math.min(...d.x)+'\nX max = '+Math.max(...d.x):'')}
function chartResult(kind,a,title){
  const d=chartData(kind,a),text=chartText(kind,a);
  if(!d)return metricCard(title,text,{ai:false});
  let s;
  if(d.labels)s=chartSVG([{type:'bar',xs:d.y.map((_,i)=>i),ys:d.y}],{cat:true,labels:d.labels.map(String)});
  else if(kind=='Line chart')s=chartSVG([{type:'line',xs:d.x,ys:d.y},{type:'dot',xs:d.x,ys:d.y}],{xlab:'Row · '+names[a[0]-1]});
  else s=chartSVG([{type:'dot',xs:d.x,ys:d.y}],{dot:true,xlab:names[a[0]-1]+'  vs  '+names[a[1]-1]});
  const card=el('section',{className:'card pop'});
  const copyB=btn('Copy data','copy',()=>copy(title+'\n'+text,copyB),'sm');
  card.append(el('div',{className:'panel-h'},el('h2',{textContent:title}),el('div',{className:'actions'},copyB)));
  const p=parse(text);
  if(d.labels){const grid=el('div',{className:'metrics'});d.labels.forEach((l,i)=>grid.append(el('div',{className:'metric'},el('div',{className:'k',textContent:(kind=='Histogram'?'From ':'Value ')+l}),el('div',{className:'v',textContent:d.y[i]}))));card.append(grid)}
  else{const grid=el('div',{className:'metrics'});p.kv.forEach(([k,v])=>grid.append(el('div',{className:'metric'},el('div',{className:'k',textContent:k}),el('div',{className:'v',textContent:fmt(v)}))));card.append(grid)}
  card.append(el('div',{className:'viz'},s));
  return card;
}

// ---------- data sheet (spreadsheet) ----------
let types=[],sel={r:0,c:0,r2:0,c2:0},undoS=[],redoS=[],clip=null,sheet=null,asked=false;
const colName=j=>(j>=26?colName(Math.floor(j/26)-1):'')+String.fromCharCode(65+j%26);
const colNum=s=>[...s].reduce((n,ch)=>n*26+ch.charCodeAt(0)-64,0)-1;
const isF=v=>typeof v=='string'&&v.length>1&&v[0]=='=';
const toNum=v=>{if(v===''||v==null)return 0;const n=Number(v);if(isNaN(n))throw '#VALUE!';return n};
const serial=v=>/^\d{4}-\d\d-\d\d$/.test(v)?Math.round(Date.parse(v)/864e5)+25569:null;
function calc(src,cell){
  const tk=src.slice(1).match(/"[^"]*"|\$?[A-Za-z]+\$?\d+(?![\w(])|[A-Za-z_][\w.]*|\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+|<=|>=|<>|\S/g)||[];
  let i=0;const peek=()=>tk[i],take=t=>{if(tk[i]===t){i++;return true}return false},need=t=>{if(!take(t))throw '#ERROR!'};
  const one=v=>{if(v&&v.range)throw '#VALUE!';return v};
  const ref=t=>{const m=t.toUpperCase().match(/^\$?([A-Z]+)\$?(\d+)$/);if(!m)throw '#NAME?';return[+m[2]-1,colNum(m[1])]};
  function cmp(){let a=cat();while(['=','<>','<','>','<=','>='].includes(peek())){const o=tk[i++],b=one(cat());let x=one(a),y=b;
    if(typeof x=='string')x=x.toLowerCase();if(typeof y=='string')y=y.toLowerCase();
    a=o=='='?x===y:o=='<>'?x!==y:o=='<'?x<y:o=='>'?x>y:o=='<='?x<=y:x>=y}return a}
  function cat(){let a=add();while(take('&'))a=String(one(a))+String(one(add()));return a}
  function add(){let a=mul();while(peek()=='+'||peek()=='-'){const o=tk[i++],b=toNum(one(mul()));a=o=='+'?toNum(one(a))+b:toNum(one(a))-b}return a}
  function mul(){let a=pow();while(peek()=='*'||peek()=='/'){const o=tk[i++],b=toNum(one(pow()));if(o=='/'&&!b)throw '#DIV/0!';a=o=='*'?toNum(one(a))*b:toNum(one(a))/b}return a}
  function pow(){let a=unary();while(take('^'))a=Math.pow(toNum(one(a)),toNum(one(unary())));return a}
  function unary(){if(take('-'))return -toNum(one(unary()));if(take('+'))return unary();let a=prim();while(take('%'))a=toNum(one(a))/100;return a}
  function prim(){
    const t=tk[i++];if(t===undefined)throw '#ERROR!';
    if(t=='('){const v=cmp();need(')');return v}
    if(t[0]=='"')return t.slice(1,-1);
    if(/^[\d.]/.test(t))return Number(t);
    if(peek()=='('){i++;const args=[];if(!take(')')){do{args.push(cmp())}while(take(',')||take(';'));need(')')}return fn(t.toUpperCase(),args)}
    if(/^(true|false)$/i.test(t))return /^true$/i.test(t);
    const a=ref(t);
    if(take(':')){const b=ref(tk[i++]||'');const out=[];
      for(let r=Math.min(a[0],b[0]);r<=Math.min(Math.max(a[0],b[0]),rows.length-1);r++){const line=[];for(let c=Math.min(a[1],b[1]);c<=Math.max(a[1],b[1]);c++)line.push(cell(r,c));out.push(line)}
      return{range:out}}
    return cell(a[0],a[1]);
  }
  const result=one(cmp());if(i<tk.length)throw '#ERROR!';
  if(typeof result=='number'&&!isFinite(result))throw '#NUM!';
  return result;
}
function fn(name,a){
  const flat=v=>v&&v.range?v.range.flat():[v];
  const all=()=>a.flatMap(flat);
  const nums=()=>a.flatMap(v=>v&&v.range?v.range.flat().filter(x=>typeof x=='number'):[toNum(v)]);
  const n=k=>{if(a[k]===undefined||a[k].range)throw '#VALUE!';return toNum(a[k])};
  const sum=x=>x.reduce((s,v)=>s+v,0),avg=x=>{if(!x.length)throw '#DIV/0!';return sum(x)/x.length};
  const vr=(x,d)=>{if(x.length<=d)throw '#DIV/0!';const m=avg(x);return sum(x.map(v=>(v-m)**2))/(x.length-d)};
  const sorted=()=>nums().sort((p,q)=>p-q);
  const test=c=>{const m=String(c).match(/^(<=|>=|<>|=|<|>)?(.*)$/),o=m[1]||'=',t=m[2],isN=t!==''&&!isNaN(t);
    return v=>{if(isN&&typeof v!='number')return o=='<>';const x=isN?v:String(v).toLowerCase(),y=isN?+t:t.toLowerCase();
      return o=='='?x===y:o=='<>'?x!==y:o=='<'?x<y:o=='>'?x>y:o=='<='?x<=y:x>=y}};
  const round=(f)=>{const p=10**(a[1]===undefined?0:n(1)),x=n(0)*p;return Math.sign(x)*f(+Math.abs(x).toPrecision(15))/p};
  const F={
    SUM:()=>sum(nums()),AVERAGE:()=>avg(nums()),MIN:()=>nums().length?Math.min(...nums()):0,MAX:()=>nums().length?Math.max(...nums()):0,
    COUNT:()=>all().filter(v=>typeof v=='number').length,COUNTA:()=>all().filter(v=>v!=='').length,
    MEDIAN:()=>{const x=sorted();if(!x.length)throw '#NUM!';return(x[(x.length-1)>>1]+x[x.length>>1])/2},
    MODE:()=>{const c=new Map();let best,top=1;for(const v of nums()){c.set(v,(c.get(v)||0)+1);if(c.get(v)>top){top=c.get(v);best=v}}if(best===undefined)throw '#N/A';return best},
    STDEV:()=>Math.sqrt(vr(nums(),1)),STDEVP:()=>Math.sqrt(vr(nums(),0)),VAR:()=>vr(nums(),1),VARP:()=>vr(nums(),0),
    IF:()=>a[0]&&toNum(a[0])?(a[1]??true):(a[2]??false),AND:()=>all().every(v=>toNum(v)),OR:()=>all().some(v=>toNum(v)),NOT:()=>!n(0),
    ROUND:()=>round(Math.round),ROUNDUP:()=>round(Math.ceil),ROUNDDOWN:()=>round(Math.floor),INT:()=>Math.floor(n(0)),
    ABS:()=>Math.abs(n(0)),SQRT:()=>Math.sqrt(n(0)),POWER:()=>Math.pow(n(0),n(1)),MOD:()=>{const d=n(1);if(!d)throw '#DIV/0!';return n(0)-d*Math.floor(n(0)/d)},
    LN:()=>Math.log(n(0)),LOG10:()=>Math.log10(n(0)),LOG:()=>Math.log(n(0))/Math.log(a[1]===undefined?10:n(1)),EXP:()=>Math.exp(n(0)),PI:()=>Math.PI,
    COUNTIF:()=>flat(a[0]).filter(test(a[1])).length,
    SUMIF:()=>{const k=flat(a[0]),s=flat(a[2]||a[0]),t=test(a[1]);return sum(k.map((v,i)=>t(v)&&typeof s[i]=='number'?s[i]:0))},
    AVERAGEIF:()=>{const k=flat(a[0]),s=flat(a[2]||a[0]),t=test(a[1]);return avg(k.map((v,i)=>t(v)?s[i]:null).filter(v=>typeof v=='number'))},
    VLOOKUP:()=>{if(!a[1]?.range||a[3]===undefined||toNum(a[3]))throw '#N/A';const k=String(a[0]).toLowerCase(),line=a[1].range.find(l=>String(l[0]).toLowerCase()===k);if(!line)throw '#N/A';const v=line[n(2)-1];if(v===undefined)throw '#REF!';return v},
    CONCAT:()=>all().join(''),LEN:()=>String(a[0]).length,UPPER:()=>String(a[0]).toUpperCase(),LOWER:()=>String(a[0]).toLowerCase()
  };
  if(!F[name])throw '#NAME?';return F[name]();
}
// Value of every cell, with cached formulas and circular-reference detection.
function evaluator(){
  const memo=new Map(),busy=new Set();
  const cell=(r,c)=>{
    if(r<0||c<0||c>=names.length||r>=rows.length)return '';
    const v=rows[r][c]??'';
    if(!isF(v)){if(v==='')return '';const d=serial(v);return d??(isNaN(v)?v:Number(v))}
    const k=r+':'+c;if(memo.has(k)){const m=memo.get(k);if(m.e)throw m.e;return m.v}
    if(busy.has(k))throw '#CIRC!';busy.add(k);
    try{const out=calc(v,cell);memo.set(k,{v:out});return out}catch(e){const code=typeof e=='string'?e:'#ERROR!';memo.set(k,{e:code});throw code}finally{busy.delete(k)}
  };
  const show=(r,c)=>{const raw=rows[r]?.[c]??'';if(!isF(raw))return raw;try{const v=cell(r,c);return typeof v=='number'?String(+v.toPrecision(12)):typeof v=='boolean'?String(v).toUpperCase():v}catch(e){return typeof e=='string'?e:'#ERROR!'}};
  return{cell,show};
}
// Text of the sheet. For analyses, errors become blanks and dates become day numbers.
function csv(forFile){
  const E=evaluator();
  const text=(r,c)=>{let v=String(E.show(r,c));if(v[0]=='#')v='';if(!forFile&&serial(v)!=null)v=String(serial(v));return v.replace(/[,;\r\n\t]/g,' ')};
  return[names,...rows.map((_,r)=>names.map((_,c)=>text(r,c))).filter(l=>l.some(v=>v!==''))].map(l=>l.join(',')).join('\n');
}
// Rewrite the references of a formula, leaving quoted text alone.
const eachRef=(f,change)=>f.replace(/"[^"]*"|(\$?)([A-Za-z]+)(\$?)(\d+)(?![\w(])/g,(m,a,col,b,row)=>col===undefined?m:change(!!a,colNum(col.toUpperCase()),!!b,+row-1));
const refText=(a,c,b,r)=>c<0||r<0?'#REF!':(a?'$':'')+colName(c)+(b?'$':'')+(r+1);
const shift=(v,dr,dc)=>isF(v)?eachRef(v,(a,c,b,r)=>refText(a,a?c:c+dc,b,b?r:r+dr)):v;
function snap(){return JSON.stringify({names,rows,types})}
function change(work){const before=snap();work();if(snap()!==before){undoS.push(before);if(undoS.length>50)undoS.shift();redoS=[]}info();sheet&&sheet.draw()}
function travel(from,to){if(!from.length)return;to.push(snap());({names,rows,types}=JSON.parse(from.pop()));info();render()}
const bounds=()=>({r1:Math.min(sel.r,sel.r2),r2:Math.max(sel.r,sel.r2),c1:Math.min(sel.c,sel.c2),c2:Math.max(sel.c,sel.c2)});
const colType=j=>types[j]||(isGender(j)?'gender':'umum');
function put(r,c,v){
  while(r>=rows.length)rows.push(names.map(()=>''));
  if(c>=names.length)return;
  let s=String(v??'').trim();
  if(!isF(s)){
    const t=colType(c);
    if(t=='gender')s=SEX[sexKey(s)]||'';
    else if(t!='teks'&&/^-?\d+,\d+$/.test(s))s=s.replace(',','.');
    if(s&&t=='angka'&&isNaN(s)){toast('Kolom '+colName(c)+' hanya menerima angka');return}
    if(s&&t=='tanggal'&&serial(s)==null){toast('Tulis tanggal sebagai TTTT-BB-HH');return}
    s=s.replace(/[,;\r\n\t]/g,' ');
  }
  rows[r][c]=s;
}
function clearSel(){change(()=>{const b=bounds();for(let r=b.r1;r<=b.r2;r++)for(let c=b.c1;c<=b.c2;c++)rows[r][c]=''})}
// Insert (d=1) or delete (d=-1) a row or column and keep formulas pointing at the same data.
function reshape(axis,d){
  const b=bounds(),at=axis=='r'?b.r1:b.c1;
  if(d<0&&(axis=='r'?rows.length:names.length)<2)return;
  change(()=>{
    if(axis=='r'){if(d>0)rows.splice(at,0,names.map(()=>''));else rows.splice(at,1)}
    else{if(d>0){let k=names.length+1;while(names.includes('var'+k))k++;names.splice(at,0,'var'+k);rows.forEach(r=>r.splice(at,0,''));types.length=names.length-1;types.splice(at,0,undefined)}else{names.splice(at,1);rows.forEach(r=>r.splice(at,1));types.splice(at,1)}}
    const move=i=>i<at?i:d<0&&i==at?-1:i+d;
    for(const line of rows)line.forEach((v,j)=>{if(isF(v))line[j]=eachRef(v,(a,c,x,r)=>axis=='r'?refText(a,c,x,move(r)):refText(a,move(c),x,r))});
  });
  if(d<0){sel.r=sel.r2=Math.min(sel.r,rows.length-1);sel.c=sel.c2=Math.min(sel.c,names.length-1)}
  render();
}
function sortBy(dir){
  change(()=>{
    const E=evaluator(),j=sel.c,used=rows.map((line,r)=>({line,r,v:String(E.show(r,j))})).filter(x=>x.line.some(v=>v!==''));
    used.sort((p,q)=>(p.v==='')-(q.v==='')||dir*p.v.localeCompare(q.v,undefined,{numeric:true}));
    const moved=used.map((x,i)=>x.line.map(v=>shift(v,i-x.r,0)));
    while(moved.length<rows.length)moved.push(names.map(()=>''));
    rows=moved;
  });
}
function fill(src,to){ // repeat the source block over the target block, adjusting references
  change(()=>{for(let r=to.r1;r<=to.r2;r++)for(let c=to.c1;c<=to.c2;c++){
    const sr=src.r1+(r-src.r1)%(src.r2-src.r1+1),sc=src.c1+(c-src.c1)%(src.c2-src.c1+1);
    if(r!=sr||c!=sc)rows[r][c]=shift(rows[sr][sc],r-sr,c-sc)}});
}
const fillDown=()=>{const b=bounds();if(b.r2>b.r1)fill({...b,r2:b.r1},b);else if(b.r1>0)fill({...b,r1:b.r1-1,r2:b.r1-1},b)};

function makeSheet(){
  sel={r:Math.min(sel.r,Math.max(0,rows.length-1)),c:Math.min(sel.c,names.length-1)};sel.r2=sel.r;sel.c2=sel.c;
  while(rows.length<100)rows.push(names.map(()=>''));info();
  genderize();
  const shown=Math.min(rows.length,2000),tds=[],heads=[],nums=[];
  const nameBox=el('input',{className:'xl-name',ariaLabel:'Alamat sel'}),bar=el('input',{className:'xl-bar',ariaLabel:'Isi sel atau rumus',placeholder:'Ketik nilai atau rumus, contoh: =AVERAGE(C1:C8)'});
  const status=el('div',{className:'xl-status'});
  const head=el('tr',{},el('th',{textContent:''}),...names.map((n,j)=>{const th=el('th',{},el('small',{textContent:colName(j)}),el('span',{textContent:n}));th.dataset.c=j;th.setAttribute('translate','no');heads.push(th);return th}));
  const body=el('tbody',{},...Array.from({length:shown},(_,r)=>{const num=el('td',{className:'n',textContent:r+1});num.dataset.r=r;nums.push(num);
    tds.push(names.map((_,c)=>{const td=el('td',{className:'x'});td.dataset.r=r;td.dataset.c=c;td.setAttribute('translate','no');return td}));return el('tr',{},num,...tds[r])}));
  const grid=el('div',{className:'grid xl',tabIndex:0},el('table',{className:'dt'},el('thead',{},head),body));
  const handle=el('i',{className:'xl-fill',title:'Seret untuk mengisi'});
  let editing=null,drag=null;
  const label=(v,c)=>colType(c)=='gender'?({1:'Laki-laki',2:'Perempuan'}[v]||v):v;
  function paint(){
    const b=bounds(),E=evaluator();
    tds.forEach((line,r)=>line.forEach((td,c)=>{const on=r>=b.r1&&r<=b.r2&&c>=b.c1&&c<=b.c2;td.classList.toggle('on',on);td.classList.toggle('cur',r==sel.r&&c==sel.c)}));
    heads.forEach((h,j)=>h.classList.toggle('on',j>=b.c1&&j<=b.c2));nums.forEach((h,i)=>h.classList.toggle('on',i>=b.r1&&i<=b.r2));
    tds[b.r2]?.[b.c2]?.append(handle);
    nameBox.value=colName(sel.c)+(sel.r+1);if(document.activeElement!==bar)bar.value=rows[sel.r]?.[sel.c]??'';
    const picked=[];for(let r=b.r1;r<=b.r2;r++)for(let c=b.c1;c<=b.c2;c++)picked.push(E.show(r,c));
    const x=picked.filter(v=>v!==''&&!isNaN(v)).map(Number),total=x.reduce((s,v)=>s+v,0);
    status.textContent=x.length>1?'Rata-rata: '+ +(total/x.length).toPrecision(10)+'   Jumlah angka: '+x.length+'   Total: '+ +total.toPrecision(12):'Siap';
  }
  function draw(){const E=evaluator();tds.forEach((line,r)=>line.forEach((td,c)=>{const v=String(label(E.show(r,c),c));td.textContent=v;td.classList.toggle('num',v!==''&&!isNaN(v));td.classList.toggle('xerr',v[0]=='#')}));paint()}
  function select(r,c,extend){
    r=Math.max(0,Math.min(shown-1,r));c=Math.max(0,Math.min(names.length-1,c));
    if(extend){sel.r2=r;sel.c2=c}else sel={r,c,r2:r,c2:c};
    paint();tds[r]?.[c]?.scrollIntoView({block:'nearest',inline:'nearest'});
  }
  function edit(first){
    const{r,c}=sel,td=tds[r]?.[c];if(!td||editing)return;
    const t=colType(c),raw=rows[r][c]??'';
    const input=t=='gender'?el('select',{},new Option('',''),new Option('Laki-laki','1'),new Option('Perempuan','2')):el('input',{type:t=='tanggal'&&!isF(raw)&&first!='='?'date':'text',inputMode:t=='angka'?'decimal':'text'});
    if(t=='gender')input.value=SEX[sexKey(first??raw)]||raw;else input.value=first!=null&&input.type=='text'?first:raw;
    const done=(save,dr=0,dc=0)=>{if(!editing)return;editing=null;const v=input.value;input.remove();if(save)change(()=>put(r,c,v));else draw();if(dr||dc)select(r+dr,c+dc);grid.focus({preventScroll:true})};
    editing=done;td.textContent='';td.append(input);input.focus();
    input.onblur=()=>done(true);
    input.onkeydown=e=>{e.stopPropagation();if(e.key=='Enter'){e.preventDefault();done(true,e.shiftKey?-1:1,0)}else if(e.key=='Tab'){e.preventDefault();done(true,0,e.shiftKey?-1:1)}else if(e.key=='Escape'){e.preventDefault();done(false)}};
  }
  grid.onpointerdown=e=>{
    if(e.target.closest('input,select'))return;
    if(e.target===handle){e.preventDefault();drag={fill:bounds()};return}
    const th=e.target.closest('th[data-c]'),num=e.target.closest('td.n[data-r]'),td=e.target.closest('td.x');
    if(!th&&!num&&!td)return;
    e.preventDefault();grid.focus({preventScroll:true});
    if(th){select(0,+th.dataset.c);select(shown-1,+th.dataset.c,true)}
    else if(num){select(+num.dataset.r,0);select(+num.dataset.r,names.length-1,true)}
    else{select(+td.dataset.r,+td.dataset.c,e.shiftKey);if(e.pointerType!='touch')drag={}}
  };
  grid.onpointerover=e=>{const td=e.target.closest('td.x');if(drag&&td&&e.buttons)select(+td.dataset.r,+td.dataset.c,true)};
  grid.onpointerup=()=>{if(drag?.fill){const s=drag.fill,b=bounds();fill(s,{r1:Math.min(s.r1,b.r1),r2:Math.max(s.r2,b.r2),c1:Math.min(s.c1,b.c1),c2:Math.max(s.c2,b.c2)})}drag=null};
  grid.ondblclick=e=>{if(e.target.closest('td.x'))edit()};
  grid.onkeydown=e=>{
    if(editing)return;
    const k=e.key,mod=e.ctrlKey||e.metaKey,step={ArrowUp:[-1,0],ArrowDown:[1,0],ArrowLeft:[0,-1],ArrowRight:[0,1]}[k];
    const stop=()=>{e.preventDefault();e.stopPropagation()};
    if(step){stop();const from=e.shiftKey?[sel.r2,sel.c2]:[sel.r,sel.c];select(from[0]+step[0],from[1]+step[1],e.shiftKey)}
    else if(k=='Enter'){stop();select(sel.r+(e.shiftKey?-1:1),sel.c)}
    else if(k=='Tab'){stop();select(sel.r,sel.c+(e.shiftKey?-1:1))}
    else if(k=='F2'){stop();edit()}
    else if(k=='Delete'||k=='Backspace'){stop();clearSel()}
    else if(mod&&k.toLowerCase()=='z'){stop();e.shiftKey?travel(redoS,undoS):travel(undoS,redoS)}
    else if(mod&&k.toLowerCase()=='y'){stop();travel(redoS,undoS)}
    else if(mod&&k.toLowerCase()=='d'){stop();fillDown()}
    else if(mod&&k.toLowerCase()=='a'){stop();select(0,0);select(shown-1,names.length-1,true)}
    else if(k.length==1&&!mod&&!e.altKey){stop();edit(k)}
  };
  bar.onkeydown=e=>{e.stopPropagation();if(e.key=='Enter'){e.preventDefault();change(()=>put(sel.r,sel.c,bar.value));grid.focus();select(sel.r+1,sel.c)}else if(e.key=='Escape'){bar.value=rows[sel.r][sel.c];grid.focus()}};
  bar.onchange=()=>change(()=>put(sel.r,sel.c,bar.value));
  nameBox.onkeydown=e=>{e.stopPropagation();const m=e.key=='Enter'&&nameBox.value.trim().toUpperCase().match(/^([A-Z]+)(\d+)$/);if(m){e.preventDefault();grid.focus();select(+m[2]-1,colNum(m[1]))}};
  const tool=(text,fn,title)=>el('button',{className:'btn sm',type:'button',textContent:text,title:title||text,onclick:()=>{fn();grid.focus({preventScroll:true})}});
  const tools=el('div',{className:'xl-tools'},
    tool('↶ Urungkan',()=>travel(undoS,redoS)),tool('↷ Ulangi',()=>travel(redoS,undoS)),
    tool('Σ Jumlah',()=>sumBelow()),tool('Isi ke bawah',fillDown),tool('Urut A→Z',()=>sortBy(1)),tool('Urut Z→A',()=>sortBy(-1)),
    tool('+ Baris',()=>reshape('r',1)),tool('− Baris',()=>reshape('r',-1)),tool('+ Kolom',()=>reshape('c',1)),tool('− Kolom',()=>reshape('c',-1)));
  function sumBelow(){const b=bounds();let{r1,r2}=b;if(r1==r2){r2=r1-1;while(r1>0&&(rows[r1-1][b.c1]??'')!=='')r1--;if(r1>r2)return toast('Tidak ada angka di atas sel ini')}
    const at=b.r1==b.r2?b.r1:b.r2+1;change(()=>{for(let c=b.c1;c<=b.c2;c++)put(at,c,'=SUM('+colName(c)+(r1+1)+':'+colName(c)+(r2+1)+')')});if(at>=shown)render();else select(at,b.c1)}
  sheet={grid,draw,select,edit:()=>!!editing};
  draw();
  return[tools,el('div',{className:'xl-formula'},nameBox,el('b',{textContent:'fx'}),bar),grid,status];
}
// Copy, cut and paste, also to and from Excel or Google Sheets (tab-separated text).
for(const type of['copy','cut','paste'])document.addEventListener(type,e=>{
  if(!sheet||!sheet.grid.isConnected||document.activeElement!==sheet.grid)return;
  e.preventDefault();const b=bounds();
  if(type=='paste'){
    const text=e.clipboardData.getData('text/plain').replace(/\r/g,'').replace(/\n$/,'');
    const own=clip&&clip.text==text,block=own?clip.cells:text.split('\n').map(l=>l.split('\t'));
    const h=Math.max(block.length,b.r2-b.r1+1),w=Math.max(block[0].length,b.c2-b.c1+1),grow=b.r1+h>rows.length;
    change(()=>{for(let i=0;i<h;i++)for(let j=0;j<w;j++){const r=b.r1+i,c=b.c1+j;let v=block[i%block.length][j%block[0].length]??'';
      if(own)v=shift(v,r-(clip.r+i%block.length),c-(clip.c+j%block[0].length));put(r,c,v)}});
    if(grow)render();
  }else{
    const E=evaluator(),lines=[],cells=[];
    for(let r=b.r1;r<=b.r2;r++){const cols=names.map((_,c)=>c).slice(b.c1,b.c2+1);lines.push(cols.map(c=>E.show(r,c)).join('\t'));cells.push(cols.map(c=>rows[r][c]))}
    clip={text:lines.join('\n'),cells,r:b.r1,c:b.c1};e.clipboardData.setData('text/plain',clip.text);
    if(type=='cut')clearSel();
  }
});
function dataView(animate){
  const root=el('div',{className:animate?'fade':''});
  const label=group=='File'?'File & data':'Data sheet';
  const head=header(label,DESC[label]);
  head.append(el('div',{className:'vtabs'},...['Data view','Variable view'].map(n=>el('button',{className:'pill'+(n==dataTab?' on':''),textContent:n,style:'border-color:transparent',onclick:()=>{dataTab=n;render()}}))));
  root.append(head);
  const card=el('section',{className:'card'});
  const tb=el('div',{className:'toolbar'},
    btn('Open CSV','open',()=>$('file').click()),btn('Save CSV','save',save),
    btn('New data','',()=>{change(newData);render()}),
    btn('Add row','plus',()=>{dataTab='Data view';change(()=>rows.push(names.map(()=>'')));render()}),
    btn('+100 baris','plus',()=>{dataTab='Data view';change(()=>{for(let i=0;i<100;i++)rows.push(names.map(()=>''))});render()}),
    btn('Add variable','plus',()=>{dataTab='Variable view';change(()=>{names.push('var'+(names.length+1));rows.forEach(r=>r.push(''))});render()}),
    btn('Load sample data','',()=>{change(()=>{types=[];sample()});toast('Sample data loaded')}));
  card.append(el('div',{className:'panel-h'},el('h2',{},svg(I.Data),dataTab),tb));
  if(dataTab=='Variable view'){
    const kinds=[['umum','Umum'],['angka','Angka'],['teks','Teks'],['tanggal','Tanggal'],['gender','Gender']];
    const body=names.map((n,i)=>{
      const name=el('input',{value:n,onchange:e=>change(()=>names[i]=e.target.value.replace(/[,;\t"]/g,' '))});
      const kind=el('select',{onchange:e=>change(()=>{types[i]=e.target.value;if(types[i]=='gender')rows.forEach(r=>{if(!isF(r[i]))r[i]=SEX[sexKey(r[i])]||r[i]})})},...kinds.map(([v,t])=>new Option(t,v)));
      kind.value=colType(i);
      return el('tr',{},el('td',{className:'n',textContent:colName(i)}),el('td',{},name),el('td',{},kind))});
    card.append(el('div',{className:'grid'},el('table',{className:'dt'},el('thead',{},el('tr',{},...['#','Name','Jenis input'].map(h=>el('th',{textContent:h})))),el('tbody',{},...body))));
  }else card.append(...makeSheet());
  if(rows.length>2000&&dataTab=='Data view')card.append(el('p',{className:'note',style:'margin:12px',textContent:'Showing the first 2000 rows. Analyses use all rows.'}));
  if(showHist)root.append(el('div',{className:'cols',style:'grid-template-columns:1fr 340px'},card,historyCard()));else root.append(card);
  return root;
}

// ---------- dialog (kept for compatibility) ----------
function ask(title,fields,done){
  const d=$('dlg'),gets=[];d.replaceChildren(el('h3',{textContent:title}));
  let units=[];
  for(const f of fields){
    if(f.startsWith('*CSV')){gets.push(()=>csv());continue}
    let box,get=()=>box.value;
    const m=f.match(/^From \((.*)\)/);if(m)units=m[1].split(', ');
    if(/column/i.test(f)){
      const multi=f.startsWith('Item');
      box=el('select',{multiple:multi},...names.map((n,i)=>new Option(n,i+1)));
      if(multi)get=()=>[...box.selectedOptions].map(o=>o.value).join(',');
    }else if(m||f=='To')box=el('select',{},...units.map(u=>new Option(u)));
    else box=el(f[0]=='*'?'textarea':'input');
    const label=f.startsWith('Item')?'Items (hold ⌘ to pick several)':m?'From':f.replace('*','').replace(' number','').replace(' column',' variable');
    d.append(el('div',{className:'field'},el('label',{textContent:label}),box));gets.push(get);
  }
  d.append(el('div',{className:'actions'},el('button',{textContent:'OK',className:'btn primary',onclick:()=>{d.close();done(gets.map(g=>g()))}}),el('button',{textContent:'Cancel',className:'btn',onclick:()=>d.close()})));
  d.showModal();
}

// ---------- virtual laboratory ----------
// Virtual laboratory: each lab has sliders [label,min,max,start,step], an optional init and a run(g,p,s,dt,t) that draws and returns a readout.
const R=Math.PI/180;
function line(g,x1,y1,x2,y2,color,w=3){g.strokeStyle=color;g.lineWidth=w;g.beginPath();g.moveTo(x1,y1);g.lineTo(x2,y2);g.stroke()}
function dot(g,x,y,r,color){g.fillStyle=color;g.beginPath();g.arc(x,y,r,0,7);g.fill()}
function box(g,x,y,w,h,color){g.fillStyle=color;g.fillRect(x,y,w,h)}
function arrow(g,x1,y1,x2,y2,color){const a=Math.atan2(y2-y1,x2-x1);line(g,x1,y1,x2,y2,color);for(const d of[2.6,-2.6])line(g,x2,y2,x2+12*Math.cos(a+d),y2+12*Math.sin(a+d),color)}
// Cartesian grid: (ox,oy) = origin in pixels, sx/sy = pixels per unit (y up). A null label hides that axis.
function axes(g,ox,oy,sx,sy,xl,yl,[l,t,r,b]=[0,0,800,420]){
  const step=s=>{const q=55/s,p=10**Math.floor(Math.log10(q));return p*(q/p<=1?1:q/p<=2?2:q/p<=5?5:10)},f=v=>String(+v.toPrecision(6));
  const ax=Math.min(Math.max(ox,l+40),r-2),ay=Math.min(Math.max(oy,t+14),b-18);
  g.save();g.setLineDash([]);g.font='12px system-ui';
  const name=(n,x,y,a)=>{g.fillStyle='#ffffff';g.textAlign=a;g.fillText(n,x,y);g.fillStyle='#999999'};g.fillStyle='#999999';
  if(xl){const d=step(sx);for(let i=Math.ceil((l-ox)/sx/d);ox+i*d*sx<=r;i++){const x=ox+i*d*sx;line(g,x,t,x,b,'#ffffff12',1);g.textAlign='center';g.fillText(f(i*d),x,ay+14)}
    line(g,l,ay,r,ay,'#888888',1);name(xl,r-6,ay-6,'right')}
  if(yl){const d=step(sy);for(let i=Math.ceil((oy-b)/sy/d);oy-i*d*sy>=t;i++){const y=oy-i*d*sy;line(g,l,y,r,y,'#ffffff12',1);if(i||!xl){g.textAlign='right';g.fillText(f(i*d),ax-5,y+4)}}
    line(g,ax,t,ax,b,'#888888',1);name(yl,ax+6,t+14,'left')}
  g.restore()}
const path=(g,pts,c,w=2)=>{g.strokeStyle=c;g.lineWidth=w;g.beginPath();pts.forEach(q=>g.lineTo(...q));g.stroke()};
const label=(g,t,x,y,c='#ffffff')=>{g.fillStyle=c;g.fillText(t,x,y)};
const shape=(g,c,q)=>{g.fillStyle=c;g.beginPath();q.forEach(p=>g.lineTo(...p));g.closePath();g.fill()};
const grad=(g,x1,y1,x2,y2,...c)=>{const q=g.createLinearGradient(x1,y1,x2,y2);c.forEach((v,i)=>q.addColorStop(i/(c.length-1),v));return q};
function car(g,x,y,roll,brake){ // x = front bumper, y = road
  dot(g,x-52,y,4,'#00000088');box(g,x-100,y-2,100,3,'#00000077');
  shape(g,grad(g,0,y-48,0,y-10,'#8a8a8a','#8a8a8a'),[[x-100,y-12],[x-99,y-28],[x-82,y-31],[x-68,y-48],[x-38,y-48],[x-20,y-31],[x-3,y-26],[x,y-12]]);
  shape(g,'#e0e0e0',[[x-77,y-31],[x-66,y-44],[x-54,y-44],[x-54,y-31]]);shape(g,'#e0e0e0',[[x-50,y-44],[x-39,y-44],[x-26,y-31],[x-50,y-31]]);
  box(g,x-6,y-24,6,6,'#e8e8e8');box(g,x-101,y-26,4,8,brake?'#a0a0a0':'#505050');
  for(const w of[x-78,x-22]){dot(g,w,y-11,12,'#222222');dot(g,w,y-11,7,'#bbbbbb');for(let i=0;i<4;i++){const a=roll+i*Math.PI/2;line(g,w,y-11,w+7*Math.cos(a),y-11+7*Math.sin(a),'#444444',2)}}}
function rocket(g,x,b,H,fuel,thrust){ // b = bottom, H = body height
  if(thrust){const n=34+Math.random()*16;shape(g,grad(g,0,b,0,b+n,'#f0f0f0','#c8c8c8','#55555500'),[[x-9,b],[x+9,b],[x,b+n]])}
  shape(g,'#8a8a8a',[[x-14,b-26],[x-30,b+2],[x-14,b-4]]);shape(g,'#8a8a8a',[[x+14,b-26],[x+30,b+2],[x+14,b-4]]);
  box(g,x-15,b-H,30,H,grad(g,x-15,0,x+15,0,'#777777','#ffffff','#888888'));
  g.fillStyle='#8a8a8a';g.beginPath();g.moveTo(x-15,b-H);g.quadraticCurveTo(x-13,b-H-22,x,b-H-32);g.quadraticCurveTo(x+13,b-H-22,x+15,b-H);g.fill();
  dot(g,x,b-H+14,7,'#555555');dot(g,x,b-H+14,5,'#e0e0e0');box(g,x+7,b-H+26,5,H-32,'#333333');box(g,x+7,b-6-(H-32)*fuel,5,(H-32)*fuel,'#c8c8c8')}
const labs=[
{name:'Energi: bandul',p:[['Panjang tali (m)',1,5,3,.1],['Sudut awal (°)',5,90,45,1],['Massa (kg)',1,10,2,1],['Gravitasi (m/s²)',1,25,10,.5],['Redaman (1/s)',0,1,0,.05]],
 init:p=>({a:p[1]*R,w:0}),
 run(g,[L,A,m,G,k],s,dt){for(let i=0;i<20;i++){s.w-=(G/L*Math.sin(s.a)+k*s.w)*dt/20;s.a+=s.w*dt/20}
  const ke=.5*m*(L*s.w)**2,pe=m*G*L*(1-Math.cos(s.a)),E=m*G*L*(1-Math.cos(A*R))||1;
  s.en=[pe,ke,E];
  const px=320,py=40,len=300,at=q=>[px+Math.sin(q)*len,py+Math.cos(q)*len],x=at(s.a)[0],y=at(s.a)[1],low=py+len,a0=A*R,sum=ke+pe||1,r=11+m;
  const text=(t,tx,ty,c='#bbbbbb')=>{g.fillStyle=c;g.textAlign='center';g.fillText(t,tx,ty)};
  axes(g,px,py+len,len/L,len/L,'x (m)','y = h (m)',[0,0,630,420]);box(g,px-70,py-12,140,10,'#8a8a8a');g.setLineDash([5,7]);
  line(g,px,py,px,low+25,'#555555',1);line(g,px-len,low,px+len,low,'#555555',1);line(g,x,y,x,low,'#8a8a8a',2);
  g.strokeStyle='#777777';g.beginPath();g.arc(px,py,len,Math.PI/2-a0,Math.PI/2+a0);g.stroke();g.setLineDash([]);
  line(g,px,py,x,y,'#ffffff',2);dot(g,px,py,6,'#ffffff');
  const glow=g.createRadialGradient(x-r/3,y-r/3,2,x,y,r);glow.addColorStop(0,'#e0e0e0');glow.addColorStop(1,'#8a8a8a');dot(g,x,y,r,glow);
  const v=s.w*L*14;if(Math.abs(v)>4)arrow(g,x,y,x+Math.cos(s.a)*v,y-Math.sin(s.a)*v,'#ffffff');
  text('h = '+(L*(1-Math.cos(s.a))).toFixed(2)+' m',x+(x<px?-60:60),(y+low)/2,'#8a8a8a');
  text('v = '+Math.abs(L*s.w).toFixed(2)+' m/s',px,400,'#ffffff');
  [['Ek',ke,'#ffffff',665],['Ep',pe,'#8a8a8a',740]].forEach(([n,val,c,bx])=>{const h=Math.min(1,val/E)*280;
    box(g,bx-22,70,44,280,'#ffffff14');box(g,bx-22,350-h,44,h,c);text(n,bx,375,c);text(Math.round(val/sum*100)+'%',bx,55,c)});
  g.textAlign='start';label(g,'θ = '+(s.a/R).toFixed(1)+'°',px+12,py+28);
  return `Sudut: ${(s.a/R).toFixed(1)}° · Tinggi: ${(L*(1-Math.cos(s.a))).toFixed(2)} m · Kecepatan: ${Math.abs(L*s.w).toFixed(2)} m/s · Energi kinetik: ${ke.toFixed(1)} J · Energi potensial: ${pe.toFixed(1)} J · Energi total: ${(ke+pe).toFixed(1)} J · Periode (sudut kecil): ${(2*Math.PI*Math.sqrt(L/G)).toFixed(2)} s`}},
{name:'Satuan: kelajuan',p:[['Speed (m/s)',1,50,20,1],['Acceleration (m/s²)',-5,5,0,.5],['Mass (kg)',1,2000,1000,1]],init:()=>({d:0,t:0}),
 run(g,[v0,a,m],s,dt){s.t+=dt;const v=Math.max(0,v0+a*s.t);s.d+=v*dt;const base=Math.floor(s.d/100)*100,X=90+(s.d-base)*7;
  axes(g,90-base*7,260,7,7,'x (m)',null);box(g,0,260,800,22,'#252525');for(let x=-((s.d*7)%60);x<800;x+=60)box(g,x,270,30,3,'#777777');
  car(g,X,260,s.d*7/12,a<0&&v>0);if(v>0){arrow(g,X+4,232,X+4+v*2,232,'#ffffff');label(g,'v',X+10,224)}
  if(a&&v>0){arrow(g,X-50,196,X-50+a*18,196,'#c8c8c8');label(g,'F = '+(m*a)+' N',X-80,185,'#c8c8c8')}
  label(g,'v = '+v.toFixed(1)+' m/s',20,40);label(g,'a = '+a+' m/s²',20,65);
  return `Time: ${s.t.toFixed(1)} s · Distance: ${s.d.toFixed(1)} m · Speed: ${v.toFixed(1)} m/s · In km/h: ${(v*3.6).toFixed(1)} km/h · In mph: ${(v*2.23694).toFixed(1)} mph · Momentum: ${(m*v).toFixed(0)} kg·m/s · Kinetic energy: ${(m*v*v/2000).toFixed(1)} kJ`}},
{name:'Vektor: penjumlahan',p:[['A length',0,10,6,.5],['A angle',0,360,20,5],['B length',0,10,4,.5],['B angle',0,360,110,5]],
 run(g,[a,t,b,u]){const ax=a*Math.cos(t*R),ay=a*Math.sin(t*R),x=ax+b*Math.cos(u*R),y=ay+b*Math.sin(u*R),k=Math.min(30,180/Math.max(a,b,Math.hypot(x,y),1)),P=(i,j)=>[400+i*k,210-j*k];
  axes(g,400,210,k,k,'x (units)','y (units)');g.setLineDash([4,5]);path(g,[P(x,0),P(x,y),P(0,y)],'#777777',1);g.setLineDash([]);arrow(g,400,210,...P(ax,ay),'#8a8a8a');arrow(g,...P(ax,ay),...P(x,y),'#8a8a8a');arrow(g,400,210,...P(x,y),'#ffffff');label(g,'A',...P(ax/2,ay/2),'#8a8a8a');label(g,'B',...P((ax+x)/2,(ay+y)/2),'#aaaaaa');label(g,'R ('+x.toFixed(1)+', '+y.toFixed(1)+')',...P(x,y));
  return `Resultant x: ${x.toFixed(2)} · Resultant y: ${y.toFixed(2)} · Length: ${Math.hypot(x,y).toFixed(2)} · Angle: ${((Math.atan2(y,x)/R+360)%360).toFixed(1)}°`}},
{name:'Pythagoras',p:[['Side a',1,8,3,1],['Side b',1,8,4,1]],
 run(g,[a,b]){const A=a*16,B=b*16,x=330,y=270;const poly=(c,q)=>{g.fillStyle=c;g.beginPath();q.forEach(p=>g.lineTo(...p));g.fill()};
  axes(g,x,y,16,16,'x (m)','y (m)');box(g,x-A,y-A,A,A,'#8a8a8a88');box(g,x,y,B,B,'#8a8a8a88');poly('#ffffff88',[[x,y-A],[x+B,y],[x+B+A,y-B],[x+A,y-A-B]]);poly('#88888888',[[x,y],[x,y-A],[x+B,y]]);label(g,'a = '+a+' m',x-62,y-A/2);label(g,'b = '+b+' m',x+B/2-20,y+20);label(g,'c = '+Math.hypot(a,b).toFixed(2)+' m',x+B/2+8,y-A/2-6);
  return `a²: ${a*a} m² · b²: ${b*b} m² · c²: ${a*a+b*b} m² · c: ${Math.hypot(a,b).toFixed(3)} m`}},
{name:'Gerak parabola',p:[['Speed (m/s)',5,50,30,1],['Angle (deg)',5,90,45,1],['Gravity (m/s²)',1,25,10,.5],['Start height (m)',0,100,0,1],['Mass (kg)',1,100,5,1]],init:()=>({t:0}),
 run(g,[v,a,G,h0,m],s,dt){const vx=v*Math.cos(a*R),vy=v*Math.sin(a*R),T=(vy+Math.sqrt(vy*vy+2*G*h0))/G,H=h0+vy*vy/(2*G),k=Math.min(690/(vx*T||1),330/(H||1));s.t=s.t>T+.8?0:s.t+dt;const P=t=>[60+vx*t*k,380-(h0+vy*t-G*t*t/2)*k],now=Math.min(s.t,T);
  axes(g,60,380,k,k,'x (m)','y (m)');for(let t=0;t<T;t+=T/40)dot(g,...P(t),2,'#888888');for(let i=0;i<30;i++)line(g,...P(now*i/30),...P(now*(i+1)/30),'#c8c8c8',3);
  const [ox,oy]=P(0),c=Math.cos(a*R),q=Math.sin(a*R);line(g,ox,oy,ox+34*c,oy-34*q,'#999999',13);dot(g,ox,oy+2,10,'#555555');
  const tx=P(T)[0];line(g,tx,380,tx,350,'#ffffff',2);shape(g,'#8a8a8a',[[tx,350],[tx+20,357],[tx,364]]);
  dot(g,...P(now),9,'#8a8a8a');dot(g,P(now)[0]-3,P(now)[1]-3,3,'#ffffff');arrow(g,...P(now),P(now)[0]+vx*2,P(now)[1]-(vy-G*now)*2,'#ffffff');
  return `Time: ${now.toFixed(2)} s · x: ${(vx*now).toFixed(1)} m · y: ${Math.max(0,h0+vy*now-G*now*now/2).toFixed(1)} m · Flight time: ${T.toFixed(2)} s · Max height: ${H.toFixed(1)} m · Range: ${(vx*T).toFixed(1)} m · Launch kinetic energy: ${(m*v*v/2).toFixed(0)} J`}},
{name:'Roket',p:[['Dry mass (kg)',100,2000,500,50],['Fuel (kg)',100,5000,1500,100],['Exhaust speed (m/s)',1000,4500,2500,100],['Burn rate (kg/s)',2,100,20,1],['Gravity (m/s²)',1,25,10,.5],['Air drag (kg/m)',0,1,0,.05]],
 init:p=>({h:0,v:0,fuel:p[1],top:0,t:0}),
 run(g,[dry,full,ve,rate,G,drag],s,dt){for(let i=0;i<30;i++){const d=dt*3/30;s.t+=d;const burn=Math.min(s.fuel,rate*d),F=burn?ve*burn/d:0,m=dry+s.fuel;s.v+=((F-drag*s.v*Math.abs(s.v))/m-G)*d;s.h+=s.v*d;s.fuel-=burn;if(s.h<=0){s.h=0;s.v=0}}
  s.top=Math.max(s.top,s.h);const top=Math.max(100,s.top*1.1),km=top>5000?1000:1,y=350-s.h*270/top,H=40+full/100;axes(g,70,380,1,270/top*km,null,km>1?'altitude (km)':'altitude (m)');const sky=Math.min(1,s.h/5000);for(let i=0;i<60;i++)dot(g,(i*137)%800,(i*71)%360,1,'rgba(255,255,255,'+sky*.7+')');box(g,0,380,800,40,'#505050');box(g,360,380,80,8,'#666666');line(g,0,380,800,380,'#888888',1);const on=s.fuel>0,mass=dry+s.fuel,thrust=on?ve*rate:0,len=F=>Math.min(90,F/(mass*G)*35);rocket(g,400,y+30,H,s.fuel/full,on);
  if(on){arrow(g,450,y,450,y-len(thrust),'#c8c8c8');label(g,'F = '+(thrust/1000).toFixed(0)+' kN',460,y-20,'#c8c8c8')}
  arrow(g,345,y-10,345,y-10+len(mass*G),'#8a8a8a');label(g,'W = '+(mass*G/1000).toFixed(1)+' kN',210,y+8,'#8a8a8a');
  label(g,'v = '+s.v.toFixed(0)+' m/s',440,y);
  return `Time: ${s.t.toFixed(1)} s · Altitude: ${s.h.toFixed(0)} m · Max altitude: ${s.top.toFixed(0)} m · Speed: ${s.v.toFixed(0)} m/s · Fuel left: ${s.fuel.toFixed(0)} kg · Thrust/weight: ${(ve*rate/((dry+full)*G)).toFixed(2)} · Delta-v: ${(ve*Math.log((dry+full)/dry)).toFixed(0)} m/s`}},
{name:'Mesin',p:[['Compression ratio',5,14,9,.5],['Displacement (L)',.5,6,2,.1],['Mean effective pressure (bar)',4,15,10,.5],['RPM',600,7000,3000,100],['Heat capacity ratio',1.2,1.67,1.4,.01]],init:()=>({a:0}),
 run(g,[r,V,mep,rpm,gamma],s,dt){s.a=(s.a+dt*rpm/600*6)%(4*Math.PI);const k=Math.floor(s.a/Math.PI),top=90+180/r,y=top+90*(1-Math.cos(s.a)),cx=400+45*Math.sin(s.a),cy=350-45*Math.cos(s.a);
  g.save();g.translate(-180,0);box(g,340,90,120,y-90,['#8a8a8a55','#8a8a8a66','#8a8a8a99','#88888866'][k]);line(g,338,90,338,310,'#888888',4);line(g,462,90,462,310,'#888888',4);line(g,338,90,462,90,'#888888',6);box(g,341,y,118,30,'#777777');box(g,341,y+5,118,3,'#333333');box(g,341,y+12,118,3,'#333333');box(g,355,k==0?92:80,30,8,'#8a8a8a');box(g,415,k==3?92:80,30,8,'#c8c8c8');if(k==2&&s.a%Math.PI<.6)for(let i=0;i<8;i++)line(g,400,102,400+24*Math.cos(i*.8),102+16*Math.sin(i*.8),'#d1d1d1',2);line(g,400,y+15,cx,cy,'#999999',8);line(g,400,350,cx,cy,'#555555',10);dot(g,400,350,10,'#888888');
  g.fillStyle='#888888';g.fillText(['Intake','Compression','Power','Exhaust'][k],500,120);g.restore();
  const Vc=V/(r-1),V1=V+Vc,p2=r**gamma,p3=p2+mep*V*(gamma-1)/(Vc*(1-r**(1-gamma))),kx=240/V1,ky=320/p3,Q=(v,p)=>[520+v*kx,370-p*ky];
  const curve=pk=>Array.from({length:41},(_,i)=>{const v=Vc+V*i/40;return Q(v,pk*(Vc/v)**gamma)});
  axes(g,520,370,kx,ky,'V (L)','p (bar)',[480,20,795,390]);path(g,curve(p2),'#aaaaaa');path(g,curve(p3),'#8a8a8a');path(g,[Q(Vc,p2),Q(Vc,p3)],'#8a8a8a');path(g,[Q(V1,1),Q(V1,p3/r**gamma)],'#aaaaaa');path(g,[Q(Vc,1),Q(V1,1)],'#777777');
  const vn=Vc+V*(1-Math.cos(s.a))/2;dot(g,...Q(vn,k==1?p2*(Vc/vn)**gamma:k==2?p3*(Vc/vn)**gamma:1),7,'#ffffff');
  const kW=mep*1e5*V/1000*rpm/120/1000;
  return `Peak pressure (ideal): ${p3.toFixed(0)} bar · Ideal efficiency: ${(100*(1-r**(1-gamma))).toFixed(1)}% · Power: ${kW.toFixed(1)} kW · Torque: ${(kW*1000/(rpm*Math.PI/30)).toFixed(0)} N·m`}},
{name:'Peluruhan radioaktif',p:[['Half-life (s)',1,20,5,1],['Starting atoms',50,400,400,50]],init:p=>({t:0,n:Array(p[1]).fill(1),h:[[0,p[1]]]}),
 run(g,[T,N],s,dt){s.t+=dt;const q=1-2**(-dt/T);s.n=s.n.map(v=>v&&Math.random()>q?1:0);s.n.forEach((v,i)=>dot(g,20+i%20*16,40+Math.floor(i/20)*17,6,v?'#ffffff':'#88888844'));
  const c=s.n.reduce((a,b)=>a+b,0),span=Math.max(4*T,s.t),kx=360/span,ky=320/N,Q=(t,n)=>[420+t*kx,370-n*ky];if(s.t-s.h[s.h.length-1][0]>span/300)s.h.push([s.t,c]);
  axes(g,420,370,kx,ky,'t (s)','N (atoms)',[370,20,795,390]);path(g,Array.from({length:81},(_,i)=>Q(span*i/80,N*2**(-span*i/80/T))),'#888888',1);path(g,s.h.map(q=>Q(...q)),'#8a8a8a');
  return `Time: ${s.t.toFixed(1)} s · Atoms left: ${c} · Theory: ${(N*2**(-s.t/T)).toFixed(0)} · Activity (theory): ${(Math.LN2/T*N*2**(-s.t/T)).toFixed(1)} Bq`}},
{name:'Celah ganda',p:[['Wavelength (nm)',400,700,550,10],['Slit separation (µm)',2,10,4,.5],['Photons per frame',1,60,12,1]],init:()=>({d:[]}),
 run(g,[w,d,flow],s){for(let i=0;i<flow&&s.d.length<5000;){const x=Math.random()*2-1,b=x*400/w,I=Math.cos(Math.PI*b*d/2)**2*(Math.sin(3*b)/(3*b||1))**2;if(Math.random()<I){s.d.push([400+x*390,40+Math.random()*340]);i++}}
  axes(g,400,385,1.95,1,'screen position x (mm)',null);s.d.forEach(q=>dot(g,...q,1.5,'#8a8a8a'));label(g,'slit-to-screen distance: 1 m',12,24);
  return `Fringe spacing: ${(w/d).toFixed(1)} mm · Photons detected: ${s.d.length} · Wavelength: ${w} nm · Slit separation: ${d} µm`}},
{name:'Partikel dalam kotak',p:[['Energy level n',1,6,2,1],['Box width (nm)',.5,3,1,.1],['Particle mass (electrons)',1,10,1,1]],
 run(g,[n,L,m],s,dt,t){const w=L*230,x0=400-w/2;axes(g,x0,370,230,75*L,'x (nm)','|ψ|² (1/nm)');line(g,x0,20,x0,370,'#cccccc',4);line(g,x0+w,20,x0+w,370,'#cccccc',4);line(g,x0,100,x0+w,100,'#777777',1);
  for(let i=0;i<w;i+=2){const q=Math.sin(n*Math.PI*i/w);box(g,x0+i,370-150*q*q,2,150*q*q,'#8a8a8a66');dot(g,x0+i,100-60*q*Math.cos(t*n*n),1.5,'#8a8a8a')}
  label(g,'ψ (relative)',x0+8,32);
  return `Electron-scale energy: ${(.376*n*n/L/L/m).toFixed(3)} eV · Nodes inside box: ${n-1}`}},
{name:'Atom hidrogen: gelombang',p:[['Bilangan kuantum n',1,4,2,1],['Bilangan azimut l',0,3,1,1],['Bilangan magnetik |m|',0,3,0,1]],
 run(g,[n,l,m],s,dt,t){l=Math.min(l,n-1);m=Math.min(m,l);const key=''+n+l+m,rmax=2.5*n*n+5;
  if(s.key!==key){s.key=key;const F=k=>k<2?1:k*F(k-1),C=(a,b)=>F(a)/F(b)/F(a-b);
    const N=Math.sqrt((2/n)**3*F(n-l-1)/(2*n*F(n+l))),R=r=>{const q=2*r/n,k=n-l-1,a=2*l+1;let L=0;for(let i=0;i<=k;i++)L+=(-1)**i*C(k+a,k-i)*q**i/F(i);return N*Math.exp(-q/2)*q**l*L};
    const P=x=>{let p=1;for(let i=1;i<=m;i++)p*=-(2*i-1)*Math.sqrt(Math.max(0,1-x*x));if(l==m)return p;let q=x*(2*m+1)*p;for(let j=m+2;j<=l;j++){const v=((2*j-1)*x*q-(j+m-1)*p)/(j-m);p=q;q=v}return q};
    const A=(2*l+1)/(4*Math.PI)*F(l-m)/F(l+m);let top=0;s.cells=[];
    for(let i=0;i<74;i++)for(let j=0;j<74;j++){const x=(i-36.5)/37*rmax,z=(36.5-j)/37*rmax,r=Math.hypot(x,z),d=R(r)**2*A*P(z/r)**2;top=Math.max(top,d);s.cells.push([10+i*5,25+j*5,d])}
    s.cells.forEach(c=>c[2]=(c[2]/top)**.35);
    s.u=Array.from({length:201},(_,i)=>{const r=rmax*i/200;return[r,r*R(r)]});s.um=Math.max(...s.u.map(q=>Math.abs(q[1])))}
  s.cells.forEach(([x,y,v])=>{if(v>.04)box(g,x,y,5,5,`rgba(119,119,119,${v.toFixed(3)})`)});
  const k=185/rmax,kx=320/rmax,ky=70/s.um,pm=s.um**2,E=-13.606/n/n;
  axes(g,195,210,k,k,'x (a₀)','z (a₀)',[10,25,380,395]);
  axes(g,465,110,kx,ky,'r (a₀)','r·R(r)',[420,20,795,200]);path(g,s.u.map(([r,u])=>[465+r*kx,110-u*ky*Math.cos(t*4/n/n)]),'#8a8a8a');
  axes(g,465,370,kx,130/pm,'r (a₀)','P(r) (1/a₀)',[420,215,795,400]);path(g,s.u.map(([r,u])=>[465+r*kx,370-u*u*130/pm]),'#c8c8c8');
  label(g,'Awan |ψ|² (irisan x–z)',12,18);
  return `Orbital: ${n}${'spdf'[l]}, |m| = ${m} · Energi: ${E.toFixed(2)} eV · Simpul radial: ${n-l-1} · Jarak rata-rata inti: ${((3*n*n-l*(l+1))/2).toFixed(1)} a₀ (${((3*n*n-l*(l+1))/2*.0529).toFixed(3)} nm) · Foton ke n = 1: ${n>1?(1239.84/(13.606+E)).toFixed(1)+' nm (selisih energi)':'sudah keadaan dasar'}`}}];


let lab=0,loop=0;
function labView(animate){
  const L=labs[lab],p=L.p.map(q=>q[3]),c=el('canvas',{width:800,height:420,className:'lab'}),g=c.getContext('2d');
  let s,t=0,last=performance.now(),shown=0,speed=1,paused=false,pairs=[],id=++loop;
  const reset=()=>{s=L.init?L.init(p):{};t=0};reset();
  const tr=(tag,...cells)=>el('tr',{},...cells.map(x=>el(tag,{},x)));
  const pills=el('div',{className:'pills',style:'padding:12px 16px',role:'tablist'},...labs.map((l,i)=>el('button',{className:'pill'+(i==lab?' on':''),textContent:l.name,onclick:()=>{lab=i;render()}})));
  const control=([name,min,max,v,step],set)=>{
    const range=el('input',{type:'range',min,max,step,value:v}),num=el('input',{type:'number',min,max,step,value:v});
    const change=e=>{if(e.target.value==='')return;const x=Math.min(max,Math.max(min,+e.target.value));range.value=num.value=x;set(x)};
    range.oninput=num.onchange=change;return el('div',{className:'seg'},el('label',{textContent:name}),range,num)};
  const settings=el('div',{},...L.p.map((q,i)=>control(q,x=>{p[i]=x;reset()})),control(['Kecepatan waktu',.1,4,1,.1],x=>speed=x));
  const energy=el('table',{className:'lt'}),live=el('table',{className:'lt'}),log=el('table',{className:'lt'});
  const pause=btn('Jeda','',()=>{paused=!paused;pause.lastChild.textContent=paused?'Putar':'Jeda'});
  const record=btn('Rekam data','plus',()=>{
    if(!log.rows.length)log.append(tr('th',...L.p.map(q=>q[0]),...pairs.map(x=>x[0])));
    log.append(tr('td',...p.map(String),...pairs.map(x=>x[1])))},'primary');
  const csvBtn=btn('Simpan rekaman (CSV)','',()=>{if(!log.rows.length)return toast('Belum ada rekaman. Tekan Rekam data dulu.');
    saveFile('calcyulus-rekaman.csv','\ufeff'+[...log.rows].map(r=>[...r.cells].map(c=>'"'+c.textContent.replace(/"/g,'""')+'"').join(',')).join('\n'))});
  const list=(...t)=>el('ul',{style:'padding-left:18px'},...t.map(x=>el('li',{textContent:x})));
  const root=el('div',{className:animate?'fade':''},header('Laboratorium virtual','Simulasi interaktif. Ubah pengaturan, amati, lalu rekam hasilnya.'));
  const stage=el('section',{className:'card'},el('div',{className:'panel-h'},el('h2',{},svg(I.Lab),L.name)),pills,el('div',{style:'padding:0 16px 16px'},c));
  const card=(title,body)=>el('section',{className:'card'},el('div',{className:'panel-h'},el('h2',{textContent:title})),el('div',{className:'labbody'},body));
  const main=el('div',{className:'side'},stage);
  if(lab==0)main.append(card('Persentase energi (Ep dan Ek)',energy));
  main.append(card('Data rekaman',el('div',{className:'logwrap'},log)));
  main.append(card('Cara menyimpan hasil',list('Tekan Rekam data untuk mencatat nilai saat ini (tekan Jeda dulu agar tepat).','Tekan Simpan rekaman (CSV). Berkas masuk ke folder unduhan (Downloads).','Simpan sebelum pindah simulasi atau memuat ulang halaman, karena rekaman akan hilang.')));
  if(lab==0)main.append(card('Satuan dan asumsi fisika',list('Satuan: panjang dan tinggi m, massa kg, gravitasi m/s², kecepatan m/s, energi J, redaman 1/s.','Beban dianggap titik massa; tali kaku dan tidak bermassa.','Ep = m·g·h, dengan h = 0 di titik terendah. Ek = ½·m·v².','Tanpa redaman, Em = Ep + Ek tetap (selisih kecil bisa muncul dari perhitungan numerik).','Redaman dimodelkan sebanding dengan kecepatan sudut.','Periode T = 2π√(L/g) hanya pendekatan sudut kecil: pada 45° periode sebenarnya sekitar 4% lebih lama, pada 90° sekitar 18%.','Massa mengubah besar energi, tetapi tidak mengubah gerak.')));
  if(L.name.startsWith('Atom'))main.append(card('Satuan, asumsi, dan cara membaca',list('a₀ = jari-jari Bohr = 0,0529 nm. Energi dalam eV.','Model: persamaan Schrödinger untuk atom hidrogen (satu elektron), tanpa spin dan efek relativistik.','Awan merah adalah peluang menemukan elektron, bukan lintasan. Warna diperkuat agar bagian redup terlihat.','Gelombang biru adalah r·R(r); geraknya melambangkan putaran fase dan sangat diperlambat. P(r) tidak berubah terhadap waktu.','l dibatasi sampai n−1 dan |m| sampai l. Nilai yang dipakai tampil di Orbital.','Perpindahan langsung ke n = 1 tidak selalu diizinkan (aturan seleksi Δl = ±1).')));
  const side=el('div',{className:'side'},
    card('Pengaturan',el('div',{className:'labset'},settings,el('div',{className:'actions'},pause,btn('Ulangi','',reset),record,csvBtn))),
    card('Pembacaan langsung',live));
  if(showHist)side.append(historyCard());
  root.append(el('div',{className:'labgrid'},main,side));
  (function frame(now){
    if(id!==loop)return;
    if(!c.isConnected){requestAnimationFrame(frame);return}
    const dt=paused?0:Math.min(.05,Math.max(0,(now-last)/1000))*speed;last=now;t+=dt;
    g.clearRect(0,0,800,420);g.font='18px system-ui';
    pairs=L.run(g,p,s,dt,t).split(' · ').map(x=>x.split(': '));
    if(now-shown>200){shown=now;
      if(s.en){const [ep,ek,first]=s.en,sum=ep+ek,row=(n,v,pc)=>tr('td',n,v.toFixed(1)+' J',el('div',{},pc.toFixed(1)+'%',el('div',{className:'meter',style:'width:'+Math.min(100,pc)+'%'})));
        energy.replaceChildren(tr('th','Energi','Nilai','Persentase'),row('Ep (potensial)',ep,sum?ep/sum*100:0),row('Ek (kinetik)',ek,sum?ek/sum*100:0),row('Total (Ep + Ek)',sum,sum?100:0),row('Hilang karena redaman',Math.max(0,first-sum),Math.max(0,(first-sum)/first*100)))}
      live.replaceChildren(...pairs.map(x=>tr('td',...x)))}
    requestAnimationFrame(frame);
  })(last);
  return root;
}

try{localStorage.removeItem('calc-history')}catch(e){} // remove old unprotected history
fetch('/list').then(r=>r.json()).then(d=>{list=d;menus();sample();go('Home');sessionStorage.getItem('lang-picked')?(sessionStorage.removeItem('lang-picked'),showLogin()):pickLang()}).catch(()=>{$('app').textContent='Could not load the calculator list.'});

// cursor-following glass light
document.addEventListener('pointermove',e=>{
  for(let n=e.target.closest&&e.target.closest('button,.menu');n;n=n.parentElement&&n.parentElement.closest('button,.menu')){
    const r=n.getBoundingClientRect();n.style.setProperty('--mx',e.clientX-r.left+'px');n.style.setProperty('--my',e.clientY-r.top+'px')}
});
// smooth entrance whenever a screen or result changes
const calm=matchMedia('(prefers-reduced-motion:reduce)').matches;
const glide=n=>{if(!calm&&n.animate)n.animate([{opacity:0,transform:'translateY(12px)'},{opacity:1,transform:'none'}],{duration:320,easing:'cubic-bezier(.2,.8,.2,1)'})};
new MutationObserver(m=>m.forEach(x=>x.addedNodes.forEach(n=>n.nodeType==1&&glide(n)))).observe($('app'),{childList:true});

// save and send
function report(){
  const results=history.map(h=>h.time+'  '+h.title+'\n'+h.text).join('\n\n');
  const tables=[...document.querySelectorAll('#app table')].map(t=>t.innerText).join('\n\n');
  return 'LAPORAN CALCYULUS\n\nDATA\n'+csv()+'\n\nHASIL\n'+(results||'Belum ada')+'\n\nTABEL DI LAYAR\n'+(tables||'Tidak ada');
}
function saveFile(name,text){
  const a=el('a',{href:URL.createObjectURL(new Blob([text],{type:'text/plain'})),download:name});
  document.body.append(a);a.click();a.remove();toast(name+' disimpan ke folder unduhan (Downloads)');
}
async function sendFile(){
  const file=new File([report()],'calcyulus-report.txt',{type:'text/plain'});
  if(navigator.canShare&&navigator.canShare({files:[file]})){
    try{await navigator.share({files:[file],title:'Calcyulus report'})}catch(e){if(e.name!='AbortError')saveFile(file.name,report())}
  }else{saveFile(file.name,report());toast('Berbagi tidak tersedia. Lampirkan berkas yang tersimpan.')}
}
const FLOPPY='<path d="M5 3h11l5 5v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z"/><path d="M8 3v5h7V3M7 21v-7h10v7"/>';
const PLANE='<path d="M21 3L10 14M21 3l-7 18-4-7-7-4z"/>';
const iconBtn=(name,paths,fn,text)=>{const b=el('button',{className:'btn',type:'button',title:name,ariaLabel:name,onclick:fn});b.append(svg(paths));if(text)b.append(el('span',{textContent:text}));return b};
$('left').append(
  iconBtn('Simpan lembar data',FLOPPY,()=>saveFile('calcyulus-data.csv',csv())),
  iconBtn('Simpan laporan',FLOPPY+'<path d="M10 17h4M10 19h4"/>',()=>saveFile('calcyulus-report.txt',report())));
document.querySelector('.right').append(iconBtn('Kirim',PLANE,sendFile));
// ---------- sidebar & silhouettes ----------
const side=el('aside',{id:'side'},el('b',{textContent:'Ruang kerja'}));
const nav=(name,text,icon,h,target)=>{const b=el('button',{type:'button',onclick:()=>{hub=h;go(target)}});b.dataset.g=name;b.append(svg(icon),el('span',{textContent:text}));side.append(b)};
nav('Home','Beranda','<path d="M3 11l9-8 9 8M5 10v10h14V10"/>','Akses','Home');
for(const [k,t] of GROUPS){if(k=='Energy')nav('Fisika','Fisika','<circle cx="12" cy="12" r="1.8"/><ellipse cx="12" cy="12" rx="10" ry="4"/><ellipse cx="12" cy="12" rx="10" ry="4" transform="rotate(60 12 12)"/><ellipse cx="12" cy="12" rx="10" ry="4" transform="rotate(120 12 12)"/>','Fisika','Home');
  if(k!='Debugger'&&!HUBS.Fisika.includes(k))nav(k,t,I[k],Object.keys(HUBS).find(h=>HUBS[h].includes(k)),k)}
document.body.append(side);
// ---------- dock: original icons in the app's greys ----------
(()=>{
const R=(x,y,w,h,r,f,x_='')=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${f}" ${x_}/>`;
const C=(x,y,r,f,x_='')=>`<circle cx="${x}" cy="${y}" r="${r}" fill="${f}" ${x_}/>`;
const P=(d,f='none',c='',w=2.5)=>`<path d="${d}" fill="${f}"${c?` stroke="${c}" stroke-width="${w}" stroke-linecap="round" stroke-linejoin="round"`:''}/>`;
const grad='<defs><linearGradient id="dkD" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#777"/><stop offset="1" stop-color="#111"/></linearGradient><linearGradient id="dkL" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#fff"/><stop offset="1" stop-color="#c4c4c4"/></linearGradient></defs>';
const D='url(#dkD)',L='url(#dkL)';
const ICON={
Home:R(4,5,56,56,10,D)+P('M14 33L32 17l18 16v19H38V40H26v12H14z',L),
File:R(10,4,44,57,5,D)+R(16,4,3,57,0,'#999')+R(52,10,6,13,2,L)+R(52,27,6,13,2,'#999')+R(25,17,22,17,3,L)+P('M29 23h14M29 28h10','none','#333'),
Data:R(7,9,50,52,7,L,'stroke="#888"')+P('M7 24V16q0-7 7-7h36q7 0 7 7v8z',D)+P('M7 36h50M7 48h50M24 24v37M41 24v37','none','#777',1.8)+R(18,4,4,11,2,'#555')+R(42,4,4,11,2,'#555'),
Analyze:C(32,33,29,'#bbb')+C(32,33,26,D)+P('M13 38a19 19 0 0 1 38 0','none','#eee',3)+P('M32 39l12-15','none','#fff',3.5)+C(32,39,4,L)+R(22,47,20,5,2,'#888'),
Graphs:'<g transform="rotate(-8 32 33)">'+R(6,9,52,48,2,L,'stroke="#999" stroke-width="2" stroke-dasharray="3 3"')+R(12,15,40,36,1,D)+P('M16 45l9-11 8 6 14-18','none','#fff',3.5)+'</g>',
Fisika:C(32,33,29,'#999')+C(32,33,26,L)+[0,60,120].map(a=>`<ellipse cx="32" cy="33" rx="22" ry="8" fill="none" stroke="#333" stroke-width="2.2" transform="rotate(${a} 32 33)"/>`).join('')+C(32,33,5,D),
Lab:'<g transform="rotate(-14 28 30)">'+R(7,10,36,40,2,L,'stroke="#999"')+R(11,14,28,26,1,'#888')+'</g><g transform="rotate(8 36 36)">'+R(17,14,40,46,2,L,'stroke="#999"')+R(21,18,32,32,1,D)+P('M32 23h10M34 23v9l-8 13q-1 3 2 3h18q3 0 2-3l-8-13v-9','none','#fff')+'</g>'
};
const bs=[...side.querySelectorAll('button')];
bs.forEach(b=>{const g=b.dataset.g,v=b.querySelector('svg'),art=ICON[g]||ICON.Home;v.setAttribute('viewBox','0 0 64 64');v.removeAttribute('fill');v.removeAttribute('stroke');v.innerHTML=grad+art});
// magnify icons near the pointer
const calmDock=matchMedia('(prefers-reduced-motion:reduce)');
side.addEventListener('pointermove',e=>{if(calmDock.matches||e.pointerType=='touch')return;const x=e.clientX,mids=bs.map(b=>{const r=b.getBoundingClientRect();return r.left+r.width/2});const base=Math.min(62,innerWidth*.11);bs.forEach((b,i)=>b.style.width=base*(1+.48*Math.max(0,1-Math.abs(x-mids[i])/(base*2.1)))+'px')});
side.addEventListener('pointerleave',()=>bs.forEach(b=>b.style.width=''));
})();
const baseMark=markNav;
markNav=()=>{baseMark();for(const b of side.querySelectorAll('button')){const g=b.dataset.g,fisika=HUBS.Fisika.includes(group)||group=='Home'&&hub=='Fisika';b.classList.toggle('on',g=='Fisika'?fisika:g==group&&!(g=='Home'&&hub=='Fisika'))}};
// ---------- ilustrasi orisinal: garis tinta, warna mengikuti tema ----------
const INK='var(--ink)',PAPER='var(--bg)';
const pth=(d,fill='none',w=2.6,c=INK)=>'<path d="'+d+'" style="fill:'+fill+';stroke:'+c+'" stroke-width="'+w+'" stroke-linecap="round" stroke-linejoin="round"/>';
const cir=(x,y,r,fill=INK,w=2.6)=>'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" style="fill:'+fill+';stroke:'+INK+'" stroke-width="'+w+'"/>';
const HAIR={
 short:['','M-19-100Q-24-128 2-128Q24-128 21-101Q14-116 4-112Q-8-108-14-113Q-17-108-19-100Z'],
 bun:[cir(-14,-126,11),'M-19-95Q-25-126 0-125Q24-126 20-96Q14-113 4-116Q-6-106-19-95Z'],
 long:[pth('M-22-108Q-26-132 2-130Q28-129 24-100Q22-76 34-64Q8-54-2-72Q-20-56-36-66Q-20-80-22-108Z',INK),'M-18-103Q-18-124 2-124Q20-124 20-103Q8-106 4-117Q-4-105-18-103Z'],
 curly:[[[-17,-110],[-8,-122],[6,-124],[17,-114],[-20,-97]].map(p=>cir(p[0],p[1],10)).join(''),'M-17-105Q0-126 19-106Q5-112-17-105Z']};
// (x,y) = pinggul; arm = [sikuX,sikuY,tanganX,tanganY]
function person({x,y,hair='short',dark=false,sit=false,flip=false,arms=[[-30,-32,-24,-4],[30,-32,24,-4]]}){
  const leg=d=>pth(d,'none',17)+pth(d,'none',1,PAPER);
  const shoe=(a,b)=>pth('M'+(a-6)+' '+b+'h17q7 1 6 7h-23z',INK);
  let s=sit?leg('M-8 0L30 4L34 52')+shoe(34,52)+leg('M4-2L48-2L56 50')+shoe(56,50)
           :leg('M-9 0L-15 66')+shoe(-15,66)+leg('M9 0L16 66')+shoe(16,66);
  const arm=([ex,ey,hx,hy],side)=>{const d='M'+side*15+'-60Q'+ex+' '+ey+' '+hx+' '+hy;return pth(d,'none',14)+pth(d,'none',9,dark?INK:PAPER)+cir(hx,hy,6,PAPER,2.2)};
  s+=HAIR[hair][0]+arm(arms[0],-1);
  s+=pth('M-6-74Q-21-70-22-52L-18 3Q0 9 18 3L22-52Q21-70 6-74Q0-66-6-74Z',dark?INK:PAPER)+pth('M-6-82V-72Q0-66 6-72V-82',PAPER);
  s+='<ellipse cx="0" cy="-99" rx="17" ry="21" style="fill:'+PAPER+';stroke:'+INK+'" stroke-width="2.6"/>'+pth(HAIR[hair][1],INK)
    +cir(-3,-99,1.6,INK,1)+cir(10,-99,1.6,INK,1)+pth('M4-99L7-90L3-89','none',1.8)+pth('M-1-84Q5-80 10-85','none',1.8)+pth('M-7-105h7M7-105h7','none',1.8);
  return '<g transform="translate('+x+' '+y+') scale('+(flip?-1:1)+' 1)">'+s+arm(arms[1],1)+'</g>';
}
const desk=(x,w,y=190)=>pth('M'+x+' '+y+'h'+w,'none',9)+pth('M'+(x+14)+' '+y+'V250M'+(x+w-14)+' '+y+'V250','none',3);
const chair=(x,y,f=1)=>pth('M'+(x-30*f)+' '+(y-58)+'q'+(-12*f)+' 30 '+2*f+' 56','none',13)+pth('M'+(x-28)+' '+(y+12)+'h56','none',11)+pth('M'+x+' '+(y+16)+'v48m-24 6q24-12 48 0','none',3);
const laptop=(x,y,f=1)=>pth('M'+x+' '+y+'h'+44*f,'none',6)+pth('M'+(x+44*f)+' '+y+'l'+14*f+' -42h'+(-34*f)+'l'+(-12*f)+' 42z',PAPER)+cir(x+32*f,y-21,3);
const note=(x,y,t,size=18)=>'<text x="'+x+'" y="'+y+'" style="fill:'+INK+';font:700 '+size+'px system-ui">'+t+'</text>';
const SCENES=[
 ['Belajar bersama',()=>chair(120,180)+chair(500,180,-1)+person({x:120,y:180,hair:'long',sit:true,arms:[[-8,-28,42,-12],[52,-30,70,-14]]})+person({x:500,y:180,hair:'short',sit:true,flip:true,dark:true,arms:[[-6,-28,44,-12],[50,-60,40,-104]]})+desk(150,320)+laptop(196,184)+laptop(424,184,-1)+pth('M292 184v-22h20v22M312 168q12 4 0 12','none',3)+note(300,80,'?',34)],
 ['Menjelaskan vektor',()=>pth('M230 30h250v150H230z',PAPER,3)+pth('M270 150V55M270 150H440M270 150L380 80m-16 1l16-1-8 14M270 150l60-90','none',3)+note(386,78,'A')+note(330,55,'B')+pth('M250 180l-10 70M460 180l10 70','none',3)+person({x:170,y:182,hair:'bun',arms:[[-34,-30,-26,0],[50,-70,84,-96]]})+chair(560,180,-1)+person({x:560,y:180,hair:'curly',sit:true,flip:true,arms:[[-4,-26,30,-18],[40,-28,34,-72]]})],
 ['Percobaan bandul',()=>pth('M240 250V40h150M225 250h60','none',5)+pth('M360 40L408 150','none',2.4)+cir(408,160,13)+pth('M360 40v150M300 150Q360 190 425 145','none',1.4)+person({x:160,y:182,hair:'curly',dark:true,arms:[[-34,-30,-20,-6],[50,-40,86,-52]]})+person({x:500,y:182,hair:'long',flip:true,arms:[[-4,-24,28,-40],[46,-26,34,-42]]})+pth('M462 126h24v32h-24zM467 135h14M467 143h14',PAPER)],
 ['Mengamati langit',()=>pth('M330 130l90-55 14 22-90 55zM366 128l-30 122M372 126l34 124M370 126v124',PAPER,3)+person({x:270,y:182,hair:'short',arms:[[-30,-30,-20,-2],[44,-28,66,-42]]})+person({x:150,y:182,hair:'bun',dark:true,arms:[[-30,-30,-24,-2],[46,-84,70,-118]]})+['470 40','520 90','450 100','560 45','230 45'].map(p=>{const [a,b]=p.split(' ').map(Number);return pth('M'+a+' '+(b-8)+'v16M'+(a-8)+' '+b+'h16','none',2)}).join('')+cir(545,170,20,PAPER)+pth('M515 182q34-4 62-24','none',2.4)],
 ['Eureka!',()=>desk(235,190,180)+pth('M270 176l14-34v-18h16v18l14 34zM350 176v-52h18v52zM390 176h22v-28h-22z',PAPER,3)+pth('M276 164h32M350 150h18','none',2)+cir(292,104,4,PAPER)+cir(302,86,6,PAPER)+person({x:170,y:182,hair:'long',dark:true,arms:[[-46,-72,-42,-118],[44,-34,82,-20]]})+person({x:490,y:182,hair:'short',flip:true,arms:[[-30,-30,-20,-4],[50,-70,42,-122]]})+cir(330,45,17,PAPER)+pth('M323 66h14M330 16v-10M302 45h-10M358 45h10M311 26l-7-7M349 26l7-7','none',2.4)],
 ['Membaca dan mencatat',()=>chair(200,180)+person({x:200,y:180,hair:'bun',sit:true,arms:[[-6,-24,34,-30],[46,-22,52,-32]]})+pth('M230 140l20 8 22-10v-28l-22 10-20-8zM250 148v-28',PAPER)+chair(470,180,-1)+person({x:470,y:180,hair:'curly',sit:true,flip:true,dark:true,arms:[[-8,-28,42,-14],[48,-28,58,-16]]})+desk(300,130)+laptop(400,184,-1)+pth('M300 182h40v-9h-36v-9h32',PAPER)]];
function scene(n){
  const [name,draw]=SCENES[((n%SCENES.length)+SCENES.length)%SCENES.length];
  const s=S('svg',{viewBox:'0 0 640 265',class:'people',role:'img','aria-label':name});s.innerHTML=draw()+pth('M20 252H620','none',2);return s;
}
const crowd=n=>scene(n),people=()=>scene(0);
// ---------- icon choices, extra people, credits ----------
const P={'Kinetik':'M4 12h12M12 7l5 5-5 5M2 7h5M2 17h5','Potensial':'M4 21h16M12 17V4M7 9l5-5 5 5','Mekanik':'M12 3v3M12 18v3M3 12h3M18 12h3M8 12a4 4 0 108 0a4 4 0 10-8 0','Hypotenuse':'M5 4v16h15zM9 8l8 8','Missing side':'M5 4v16h15M9 12a3 3 0 115 2l-2 1','Sin, cos, tan':'M2 12q5-12 10 0t10 0','Uniform motion':'M3 12h16M14 7l5 5-5 5','Uniform acceleration':'M4 6l6 6-6 6M12 6l6 6-6 6','Free fall':'M9 5a3 3 0 106 0a3 3 0 10-6 0M12 10v11M8 17l4 4 4-4','Projectile':'M3 20Q12-6 21 20','Descriptive':'M4 20V12M10 20V4M16 20v-9M2 20h20','Correlation and linear regression':'M4 4v16h16M7 17L19 6M9 12h.1M15 14h.1','Reliability (Cronbach)':'M12 3l8 3v6q-1 7-8 9-7-2-8-9V6zM8 12l3 3 5-6','Frequencies':'M4 6h16M4 12h11M4 18h6','Independent t-test (Welch)':'M3 18q4-20 8 0M13 18q4-14 8 0','Paired t-test':'M6 6v12M18 6v12M6 9h12M6 15h12','One-way ANOVA':'M5 20v-6M12 20V6M19 20v-10M3 10h4M10 3h4M17 6h4','Chi-square':'M4 4h16v16H4zM12 4v16M4 12h16','Energi: bandul':'M5 3h14M12 3l6 13M16 18a2.5 2.5 0 105 0a2.5 2.5 0 10-5 0','Satuan: kelajuan':'M3 17a9 9 0 1118 0M12 17l5-6','Vektor: penjumlahan':'M4 20L18 6M11 6h7v7','Pythagoras':'M5 19V5l14 14z','Gerak parabola':'M3 20Q12-6 21 20M19 16h.1','Roket':'M12 2q6 6 3 14H9Q6 8 12 2M9 14l-4 6 4-2M15 14l4 6-4-2','Mesin':'M7 3h10v9H7zM12 12v5M9 19a3 3 0 106 0a3 3 0 10-6 0','Peluruhan radioaktif':'M12 12h.1M12 3a9 9 0 019 9M4 17a9 9 0 010-10M17 20a9 9 0 01-10 0','Celah ganda':'M9 2v6M9 11v3M9 17v5M15 5q4 7 0 14M19 3q5 9 0 18','Partikel dalam kotak':'M3 3v18h18V3M3 13q4-9 9 0t9 0','Atom hidrogen: gelombang':'M10 12a2 2 0 104 0a2 2 0 10-4 0M3 12a9 4 0 1018 0a9 4 0 10-18 0','Histogram':'M4 20V10h5V4h6v9h5v7z','Bar chart':'M5 20V9M12 20V4M19 20v-7','Line chart':'M3 17l6-7 4 4 8-9','Scatter plot':'M6 17h.1M9 11h.1M13 14h.1M16 7h.1M19 10h.1'};
const G={File:I.File,Data:I.Data,Analyze:I.Analyze,Graphs:I.Graphs,Energy:I.Energy,'Unit converter':I['Unit converter'],Vector:I.Vector,Pythagoras:I.Pythagoras,Kinematics:I.Kinematics};
const tile=(name,paths,fn)=>{const b=el('button',{type:'button',className:'tile',title:name,ariaLabel:name,onclick:fn});b.append(svg(paths));return b};
function credits(){const d=$('dlg');d.replaceChildren(el('h3',{textContent:'Kredit'}),el('p',{textContent:'Calcyulus v2, oleh open based.'}),el('p',{textContent:'Pustaka: cpp-httplib (yhirose) dan JSON for Modern C++ (Niels Lohmann), lisensi MIT.'}),el('button',{className:'btn',textContent:'Tutup',onclick:()=>d.close()}));d.showModal()}
homeView=animate=>{
  const items=hub=='Akses'?[tile('Simulasi bandul',I.play,()=>{lab=0;hub='Lab virtual';go('Lab')}),tile('Kredit','<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7h.1"/>',credits),tile('Keluar','<path d="M9 21H4V3h5M16 17l5-5-5-5M21 12H9"/>',signOut)]
    :HUBS[hub].map(g=>tile(GROUPS.find(x=>x[0]==g)[1],G[g],()=>go(g)));
  const art=hub=='Akses'?people():crowd(Object.keys(HUBS).indexOf(hub));
  return el('div',{className:(animate?'fade ':'')+'hubpage centre'},header(hub,''),el('div',{className:'tiles'},...items),art);
};
const baseRender=render;
let art=0;
render=animate=>{baseRender(animate);for(const b of $('bottom')?.children||[])b.title=b.ariaLabel=b.dataset.h;
  for(const b of $('app').querySelectorAll('.pill')){const t=b.textContent;if(P[t]){b.classList.add('iconed');b.title=t;b.ariaLabel=t;b.replaceChildren(svg('<path d="'+P[t]+'"/>'))}}
  if(view!='home'){if(animate)art++;$('app').firstChild.append(crowd(art))}};


// ---------- nama untuk tombol tanpa teks: arahkan kursor, fokus keyboard, atau tekan lama ----------
$('histBtn').title=$('histBtn').ariaLabel='Hasil terbaru';$('theme').title=$('theme').ariaLabel='Ganti mode terang/gelap';
const tip=el('div',{id:'tip',role:'tooltip',hidden:true});document.body.append(tip);
let held=0,longPress=false;
const hideTip=()=>{clearTimeout(held);tip.hidden=true};
function showTip(b){
  if(!b||!b.isConnected||b.innerText.trim())return;
  const name=b.title||b.dataset.tip||b.ariaLabel;if(!name)return;
  b.dataset.tip=name;b.ariaLabel=name;b.removeAttribute('title');
  tip.textContent=name;tip.hidden=false;
  const r=b.getBoundingClientRect(),w=tip.offsetWidth,h=tip.offsetHeight;
  tip.style.left=Math.max(6,Math.min(innerWidth-w-6,r.left+r.width/2-w/2))+'px';
  tip.style.top=(r.bottom+h+10<innerHeight?r.bottom+8:r.top-h-8)+'px';
}
const btnOf=e=>e.target.closest&&e.target.closest('button');
document.addEventListener('pointerover',e=>{if(e.pointerType!='touch'){const b=btnOf(e);b?showTip(b):hideTip()}});
document.addEventListener('focusin',e=>{const b=btnOf(e);if(b&&b.matches(':focus-visible'))showTip(b)});
document.addEventListener('focusout',hideTip);
document.addEventListener('pointerdown',e=>{hideTip();longPress=false;const b=btnOf(e);if(e.pointerType=='touch'&&b)held=setTimeout(()=>{showTip(b);longPress=!tip.hidden},500)});
for(const n of['pointerup','pointercancel'])document.addEventListener(n,e=>{if(e.pointerType=='touch'){clearTimeout(held);setTimeout(()=>tip.hidden=true,1200)}});
document.addEventListener('click',e=>{if(longPress){longPress=false;e.preventDefault();e.stopPropagation()}},true);
addEventListener('scroll',hideTip,true);

// ---------- terjemahan tampilan ----------
const ID={"A and B": "A dan B", "From magnitude and angle": "Dari besar dan sudut", "Magnitude and direction": "Besar dan arah", "Scale": "Perkalian skalar", "Resultant of many": "Resultan banyak vektor", "Projection": "Proyeksi", "Area and relations": "Luas dan hubungan", "Distance and midpoint": "Jarak dan titik tengah", "Triple product": "Hasil kali tripel", "Hypotenuse": "Sisi miring", "Missing side": "Sisi yang belum diketahui", "Sin, cos, tan": "Sin, cos, tan", "Uniform motion": "Gerak lurus beraturan", "Uniform acceleration": "Gerak lurus berubah beraturan", "Free fall": "Jatuh bebas", "Projectile": "Gerak parabola", "Length": "Panjang", "Mass": "Massa", "Time": "Waktu", "Speed": "Kelajuan", "Area": "Luas", "Descriptive": "Deskriptif", "Correlation and linear regression": "Korelasi dan regresi linear", "Reliability (Cronbach)": "Reliabilitas (Cronbach)", "Frequencies": "Frekuensi", "Independent t-test (Welch)": "Uji t independen (Welch)", "Paired t-test": "Uji t berpasangan", "One-way ANOVA": "ANOVA satu arah", "Chi-square": "Khi-kuadrat", "Histogram": "Histogram", "Bar chart": "Diagram batang", "Line chart": "Diagram garis", "Scatter plot": "Diagram sebar", "Value": "Nilai", "From": "Dari", "To": "Ke", "Result": "Hasil", "Side a": "Sisi a", "Side b": "Sisi b", "Hypotenuse c": "Sisi miring c", "Angle": "Sudut", "Scalar k": "Skalar k", "Magnitude": "Besar", "A as x,y,z": "A sebagai x,y,z", "B as x,y,z": "B sebagai x,y,z", "C as x,y,z": "C sebagai x,y,z", "Initial velocity": "Kecepatan awal", "Acceleration": "Percepatan", "Angle from +x": "Sudut dari +x", "Elevation from xy-plane": "Elevasi dari bidang xy", "Vectors": "Vektor", "Initial velocity (m/s)": "Kecepatan awal (m/s)", "Acceleration (m/s2)": "Percepatan (m/s2)", "Time (s)": "Waktu (s)", "Angle (deg)": "Sudut (°)", "Final velocity (m/s)": "Kecepatan akhir (m/s)", "Displacement (m)": "Perpindahan (m)", "Distance (m)": "Jarak (m)", "Impact speed (m/s)": "Kelajuan saat tiba (m/s)", "Flight time (s)": "Waktu di udara (s)", "Max height (m)": "Tinggi maksimum (m)", "Horizontal range (m)": "Jangkauan mendatar (m)", "Sum x": "Jumlah x", "Sum y": "Jumlah y", "Sum z": "Jumlah z", "Dot": "Hasil kali titik", "Cross x": "Hasil kali silang x", "Cross y": "Hasil kali silang y", "Cross z": "Hasil kali silang z", "Count": "Banyak", "Distance": "Jarak", "Parallelogram area": "Luas jajar genjang", "Triangle area": "Luas segitiga", "Parallelepiped volume": "Volume paralelepipedum", "Mean": "Rata-rata", "Median": "Median", "Std dev": "Simpangan baku", "Min": "Minimum", "Max": "Maksimum", "Slope": "Kemiringan", "Intercept": "Titik potong", "Points": "Titik", "Column number": "Nomor kolom", "Column": "Kolom", "X column": "Kolom X", "Y column": "Kolom Y", "Test column": "Kolom uji", "Group column": "Kolom kelompok", "Before column": "Kolom sebelum", "After column": "Kolom sesudah", "Raw output": "Keluaran mentah", "Data view": "Tampilan data", "Variable view": "Tampilan variabel", "Open CSV": "Buka CSV", "Save CSV": "Simpan CSV", "New data": "Data baru", "Add row": "Tambah baris", "Add variable": "Tambah variabel", "Load sample data": "Muat data contoh", "Data sheet": "Lembar data", "File & data": "Berkas & data", "Draw chart": "Buat grafik", "Tips": "Tips", "Ask": "Tanya", "Ask about this topic…": "Tanya tentang topik ini…", "Explain latest result": "Jelaskan hasil terakhir", "Speed (m/s)": "Kelajuan (m/s)", "Acceleration (m/s²)": "Percepatan (m/s²)", "Mass (kg)": "Massa (kg)", "A length": "Panjang A", "A angle": "Sudut A", "B length": "Panjang B", "B angle": "Sudut B", "Gravity (m/s²)": "Gravitasi (m/s²)", "Start height (m)": "Tinggi awal (m)", "Dry mass (kg)": "Massa kosong (kg)", "Fuel (kg)": "Bahan bakar (kg)", "Compression ratio": "Rasio kompresi", "Half-life (s)": "Waktu paruh (s)", "Altitude": "Ketinggian", "Mechanical energy stays constant without friction: Ep turns into Ek and back.": "Tanpa gesekan, energi mekanik tetap: Ep berubah menjadi Ek dan sebaliknya.", "Add vectors by components: x with x, y with y.": "Jumlahkan vektor per komponen: x dengan x, y dengan y.", "The hypotenuse is always the longest side.": "Sisi miring selalu sisi terpanjang.", "Check units and data before trusting a result.": "Periksa satuan dan data sebelum memercayai hasil.", "Change one setting at a time and record the data, so you can see its effect.": "Ubah satu pengaturan setiap kali lalu rekam datanya agar pengaruhnya terlihat.", "Parallel (1 = yes)": "Sejajar (1 = ya)", "Perpendicular (1 = yes)": "Tegak lurus (1 = ya)", "Coplanar (1 = yes)": "Sebidang (1 = ya)", "List what is known (v, a, t, s) before choosing a formula. This app uses g = 10 m/s².": "Tulis yang diketahui (v, a, t, s) sebelum memilih rumus. Aplikasi ini memakai g = 10 m/s²."};
const trID=t=>{const k=t.trim();if(!k)return t;if(ID[k])return t.replace(k,ID[k]);
  const i=k.indexOf(' = ');return i>0&&ID[k.slice(0,i)]?ID[k.slice(0,i)]+k.slice(i):t.includes(' · ')?t.split(' · ').map(trID).join(' · '):t};
// ---------- bahasa: en, id, ar, ko, fr, es ----------
const LANGS={en:'English',id:'Bahasa Indonesia',ar:'العربية',ko:'한국어',fr:'Français',es:'Español'};
const lang=store('calc-lang');
const T=`Load sample data|Muat data contoh|تحميل بيانات نموذجية|예제 데이터 불러오기|Charger un exemple|Cargar datos de ejemplo
Sign in to Calcyulus|Masuk ke Calcyulus|تسجيل الدخول|로그인|Connexion|Iniciar sesión
Sign in|Masuk|دخول|로그인|Se connecter|Entrar
Register|Daftar|تسجيل|가입|S’inscrire|Registrarse
Create account|Buat akun|إنشاء حساب|계정 만들기|Créer un compte|Crear cuenta
I have an account|Sudah punya akun|لدي حساب|계정이 있습니다|J’ai un compte|Ya tengo cuenta
Username|Nama pengguna|اسم المستخدم|사용자 이름|Nom d’utilisateur|Usuario
Password|Kata sandi|كلمة المرور|비밀번호|Mot de passe|Contraseña
Date of birth|Tanggal lahir|تاريخ الميلاد|생년월일|Date de naissance|Fecha de nacimiento
Gender|Gender|الجنس|성별|Genre|Género
Region|Wilayah (region)|المنطقة|지역|Région|Región
Choose gender|Pilih gender|اختر الجنس|성별 선택|Choisir le genre|Elegir género
Male|Laki-laki|ذكر|남성|Homme|Hombre
Female|Perempuan|أنثى|여성|Femme|Mujer
No account? Press Register. Password needs 8+ characters. A forgotten password cannot be recovered.|Belum punya akun? Tekan Daftar. Kata sandi minimal 8 karakter. Kata sandi yang lupa tidak bisa dipulihkan.|ليس لديك حساب؟ اضغط تسجيل. كلمة المرور 8 أحرف على الأقل، ولا يمكن استعادتها.|계정이 없으면 가입을 누르세요. 비밀번호는 8자 이상이며 복구할 수 없습니다.|Pas de compte ? Appuyez sur S’inscrire. 8 caractères minimum. Mot de passe irrécupérable.|¿Sin cuenta? Pulsa Registrarse. Mínimo 8 caracteres. La contraseña no se puede recuperar.
Checking…|Memeriksa…|جارٍ التحقق…|확인 중…|Vérification…|Comprobando…
Complete date of birth, gender and region.|Lengkapi tanggal lahir, gender, dan wilayah dengan benar.|أكمل تاريخ الميلاد والجنس والمنطقة.|생년월일, 성별, 지역을 입력하세요.|Complétez la date de naissance, le genre et la région.|Completa fecha de nacimiento, género y región.
Wrong username or password|Nama pengguna atau kata sandi salah|اسم المستخدم أو كلمة المرور خطأ|사용자 이름 또는 비밀번호가 틀립니다|Identifiants incorrects|Usuario o contraseña incorrectos
Username already taken|Nama pengguna sudah dipakai|اسم المستخدم مستخدم|이미 사용 중인 이름입니다|Nom déjà utilisé|El usuario ya existe
Password needs 8+ characters|Kata sandi minimal 8 karakter|كلمة المرور 8 أحرف على الأقل|비밀번호는 8자 이상|8 caractères minimum|Mínimo 8 caracteres
Username: 3-32 letters, numbers, . - _|Nama pengguna 3-32 karakter: huruf, angka, titik, - atau _|الاسم: 3-32 حرفًا أو رقمًا أو . - _|이름: 3-32자 (문자, 숫자, . - _)|Nom : 3-32 lettres, chiffres, . - _|Usuario: 3-32 letras, números, . - _
Too many attempts. Wait 1 minute.|Terlalu banyak percobaan. Tunggu 1 menit.|محاولات كثيرة. انتظر دقيقة.|시도가 너무 많습니다. 1분 기다리세요.|Trop d’essais. Attendez 1 minute.|Demasiados intentos. Espera 1 minuto.
Do you already have the data file?|Apakah Anda sudah punya file datanya?|هل لديك ملف البيانات؟|데이터 파일이 있나요?|Avez-vous déjà le fichier ?|¿Ya tienes el archivo de datos?
CSV or TXT. The first row holds variable names.|File CSV atau TXT. Baris pertama berisi nama variabel.|ملف CSV أو TXT، والصف الأول أسماء المتغيرات.|CSV/TXT. 첫 행은 변수 이름입니다.|CSV ou TXT. La 1re ligne contient les noms.|CSV o TXT. La primera fila tiene los nombres.
Yes, open file|Ya, buka file|نعم، افتح الملف|예, 파일 열기|Oui, ouvrir|Sí, abrir
No, type it in|Belum, isi manual|لا، إدخال يدوي|아니요, 직접 입력|Non, saisir|No, escribir
Use current data|Pakai data yang ada|استخدم البيانات الحالية|현재 데이터 사용|Données actuelles|Usar datos actuales
Undo|↶ Urungkan|↶ تراجع|↶ 실행 취소|↶ Annuler|↶ Deshacer
Redo|↷ Ulangi|↷ إعادة|↷ 다시 실행|↷ Rétablir|↷ Rehacer
Sum|Σ Jumlah|Σ مجموع|Σ 합계|Σ Somme|Σ Suma
Fill down|Isi ke bawah|تعبئة لأسفل|아래로 채우기|Recopier en bas|Rellenar abajo
Sort A→Z|Urut A→Z|فرز تصاعدي|오름차순|Trier A→Z|Ordenar A→Z
Sort Z→A|Urut Z→A|فرز تنازلي|내림차순|Trier Z→A|Ordenar Z→A
+ Row|+ Baris|+ صف|+ 행|+ Ligne|+ Fila
− Row|− Baris|− صف|− 행|− Ligne|− Fila
+ Column|+ Kolom|+ عمود|+ 열|+ Colonne|+ Columna
− Column|− Kolom|− عمود|− 열|− Colonne|− Columna
+100 rows|+100 baris|+100 صف|+100행|+100 lignes|+100 filas
Ready|Siap|جاهز|준비|Prêt|Listo
Input type|Jenis input|نوع الإدخال|입력 유형|Type de saisie|Tipo de entrada
General|Umum|عام|일반|Standard|General
Number|Angka|رقم|숫자|Nombre|Número
Text|Teks|نص|텍스트|Texte|Texto
Date|Tanggal|تاريخ|날짜|Date|Fecha
Data not saved yet|Data belum tersimpan|لم تُحفظ البيانات|아직 저장되지 않음|Données non enregistrées|Datos sin guardar
Explore|Eksplorasi|استكشاف|탐색|Explorer|Explorar
Normality (Shapiro-Wilk)|Uji normalitas (Shapiro-Wilk)|اختبار التوزيع الطبيعي|정규성 검정|Normalité (Shapiro-Wilk)|Normalidad (Shapiro-Wilk)
One-sample t-test|Uji-t satu sampel|اختبار t لعينة واحدة|일표본 t검정|Test t à un échantillon|Prueba t de una muestra
Levene (homogeneity)|Levene (homogenitas)|اختبار ليفين|Levene 등분산 검정|Levene (homogénéité)|Levene (homogeneidad)
Spearman correlation|Korelasi Spearman|ارتباط سبيرمان|Spearman 상관|Corrélation de Spearman|Correlación de Spearman
Multiple linear regression|Regresi linear berganda|الانحدار الخطي المتعدد|다중 선형 회귀|Régression multiple|Regresión múltiple
Home|Beranda|الرئيسية|홈|Accueil|Inicio
Workspace|Ruang kerja|مساحة العمل|작업 공간|Espace de travail|Espacio de trabajo
Files & data|Berkas & data|الملفات والبيانات|파일 및 데이터|Fichiers et données|Archivos y datos
Data sheet|Lembar data|جدول البيانات|데이터 시트|Feuille de données|Hoja de datos
Analysis (statistics)|Analisis (statistik)|التحليل الإحصائي|분석 (통계)|Analyse (statistiques)|Análisis (estadística)
Graphs|Grafik|الرسوم البيانية|그래프|Graphiques|Gráficos
Physics|Fisika|الفيزياء|물리|Physique|Física
Virtual laboratory|Laboratorium virtual|المختبر الافتراضي|가상 실험실|Laboratoire virtuel|Laboratorio virtual
Energy|Energi|الطاقة|에너지|Énergie|Energía
Unit converter|Konversi satuan|محول الوحدات|단위 변환|Conversion d’unités|Conversor de unidades
Vector|Vektor|المتجهات|벡터|Vecteurs|Vectores
Pythagoras & trigonometry|Pythagoras & trigonometri|فيثاغورس والمثلثات|피타고라스와 삼각법|Pythagore et trigonométrie|Pitágoras y trigonometría
Kinematics|Kinematika|علم الحركة|운동학|Cinématique|Cinemática
Access|Akses|الوصول|시작|Accès|Acceso
Data|Data|البيانات|데이터|Données|Datos
Analysis|Analisis|التحليل|분석|Analyse|Análisis
Virtual lab|Lab virtual|المختبر|실험실|Labo virtuel|Laboratorio
Calculate|Hitung|احسب|계산|Calculer|Calcular
Clear|Bersihkan|مسح|지우기|Effacer|Borrar
Copy|Salin|نسخ|복사|Copier|Copiar
Recent results|Hasil terbaru|أحدث النتائج|최근 결과|Résultats récents|Resultados recientes
Delete|Hapus|حذف|삭제|Supprimer|Eliminar
Fill in the data and press Enter. Results appear here.|Isi data lalu tekan Enter. Hasil muncul di sini.|أدخل البيانات ثم اضغط Enter. تظهر النتائج هنا.|데이터를 입력하고 Enter를 누르세요. 결과가 여기에 표시됩니다.|Saisissez les données puis appuyez sur Entrée.|Introduce los datos y pulsa Enter.
Save data sheet|Simpan lembar data|حفظ البيانات|데이터 저장|Enregistrer les données|Guardar datos
Save report|Simpan laporan|حفظ التقرير|보고서 저장|Enregistrer le rapport|Guardar informe
Send|Kirim|إرسال|보내기|Envoyer|Enviar
Light/dark mode|Ganti mode terang/gelap|الوضع الفاتح/الداكن|밝게/어둡게|Mode clair/sombre|Modo claro/oscuro
Language|Bahasa|اللغة|언어|Langue|Idioma
Pendulum simulation|Simulasi bandul|محاكاة البندول|진자 시뮬레이션|Simulation du pendule|Simulación del péndulo
Credits|Kredit|الشكر|만든 사람|Crédits|Créditos
Sign out|Keluar|خروج|로그아웃|Se déconnecter|Salir
Sign in to Calcyulus|Masuk ke Calcyulus|تسجيل الدخول إلى Calcyulus|Calcyulus 로그인|Connexion à Calcyulus|Iniciar sesión en Calcyulus
Username|Nama pengguna|اسم المستخدم|사용자 이름|Nom d’utilisateur|Usuario
Password|Kata sandi|كلمة المرور|비밀번호|Mot de passe|Contraseña
Sign in|Masuk|دخول|로그인|Se connecter|Entrar
Register|Daftar|تسجيل|가입|S’inscrire|Registrarse
Continue without account|Lanjut tanpa akun|المتابعة دون حساب|계정 없이 계속|Continuer sans compte|Continuar sin cuenta
Wrong username or password.|Nama pengguna atau kata sandi salah.|اسم المستخدم أو كلمة المرور غير صحيحة.|사용자 이름 또는 비밀번호가 틀립니다.|Identifiants incorrects.|Usuario o contraseña incorrectos.
Registration is not available yet.|Pendaftaran belum tersedia.|التسجيل غير متاح بعد.|아직 가입할 수 없습니다.|Inscription pas encore disponible.|El registro aún no está disponible.
Demo mode: guru / demo123. No real accounts yet.|Mode contoh: guru / demo123.|وضع تجريبي: guru / demo123|데모: guru / demo123|Mode démo : guru / demo123|Modo demo: guru / demo123
A and B|A dan B|A و B|A와 B|A et B|A y B
Magnitude and direction|Besar dan arah|المقدار والاتجاه|크기와 방향|Norme et direction|Magnitud y dirección
Projection|Proyeksi|الإسقاط|사영|Projection|Proyección
Kinetic|Kinetik|حركية|운동|Cinétique|Cinética
Potential|Potensial|كامنة|위치|Potentielle|Potencial
Mechanical|Mekanik|ميكانيكية|역학적|Mécanique|Mecánica
Uniform motion|Gerak lurus beraturan|حركة منتظمة|등속 운동|Mouvement uniforme|Movimiento uniforme
Uniform acceleration|Gerak lurus berubah beraturan|تسارع منتظم|등가속도 운동|Accélération uniforme|Aceleración uniforme
Free fall|Jatuh bebas|سقوط حر|자유 낙하|Chute libre|Caída libre
Projectile|Gerak parabola|حركة المقذوفات|포물선 운동|Projectile|Proyectil
Mass (kg)|Massa (kg)|الكتلة (kg)|질량 (kg)|Masse (kg)|Masa (kg)
Speed (m/s)|Kecepatan (m/s)|السرعة (m/s)|속력 (m/s)|Vitesse (m/s)|Velocidad (m/s)
Height (m)|Tinggi (m)|الارتفاع (m)|높이 (m)|Hauteur (m)|Altura (m)
Time (s)|Waktu (s)|الزمن (s)|시간 (s)|Temps (s)|Tiempo (s)
Value|Nilai|القيمة|값|Valeur|Valor
From|Dari|من|원래 단위|De|De
To|Ke|إلى|바꿀 단위|Vers|A
Result|Hasil|النتيجة|결과|Résultat|Resultado
Raw output|Keluaran mentah|المخرجات|원본 출력|Sortie brute|Salida sin formato
Open CSV|Buka CSV|فتح CSV|CSV 열기|Ouvrir CSV|Abrir CSV
Save CSV|Simpan CSV|حفظ CSV|CSV 저장|Enregistrer CSV|Guardar CSV
Add row|Tambah baris|إضافة صف|행 추가|Ajouter une ligne|Añadir fila
Add variable|Tambah variabel|إضافة متغير|변수 추가|Ajouter une variable|Añadir variable
Pause|Jeda|إيقاف مؤقت|일시정지|Pause|Pausa
Restart|Ulangi|إعادة|다시 시작|Recommencer|Reiniciar
Record data|Rekam data|تسجيل البيانات|데이터 기록|Enregistrer|Registrar datos
Settings|Pengaturan|الإعدادات|설정|Réglages|Ajustes
Live readings|Pembacaan langsung|القراءات المباشرة|실시간 값|Mesures en direct|Lecturas en vivo
Tips|Tips|نصائح|도움말|Conseils|Consejos
Ask|Tanya|اسأل|질문|Demander|Preguntar`;
const rows_=T.split('\n').map(l=>l.split('|')),col=Object.keys(LANGS).indexOf(lang||'id'),MAP={};
for(const r of rows_)MAP[r[0]]=MAP[r[1]]=r[col];
for(const [a,b] of [['Nama pengguna atau kata sandi tidak sesuai. Coba lagi.','Wrong username or password.'],['Mode contoh: guru / demo123. Belum ada akun sungguhan.','Demo mode: guru / demo123. No real accounts yet.'],['Pendaftaran belum tersedia pada versi ini.','Registration is not available yet.']])MAP[a]=MAP[b];
Object.assign(MAP,{'File & data':MAP['Files & data'],'Analyze (statistics)':MAP['Analysis (statistics)'],Vectors:MAP.Vector,Hitungan:MAP.Physics,'Hasil terbaru':MAP['Recent results']});
const tr1=t=>{const k=t.trim();if(!k)return t;if(MAP[k])return t.replace(k,MAP[k]);
  const i=k.indexOf(' = ');if(i>0&&MAP[k.slice(0,i)])return MAP[k.slice(0,i)]+k.slice(i);
  return lang=='id'&&ID[k]?t.replace(k,ID[k]):t};
function translate(root){
  const w=document.createTreeWalker(root,NodeFilter.SHOW_TEXT);
  for(let n;(n=w.nextNode());){if(n.parentElement.closest('script,style,textarea,.listing,dt,#langs,[translate=no]'))continue;const v=tr1(n.nodeValue);if(v!==n.nodeValue)n.nodeValue=v}
  for(const e of root.querySelectorAll('[title],[aria-label],[data-tip]'))for(const a of['title','aria-label','data-tip']){const o=e.getAttribute(a);if(o&&MAP[o]&&MAP[o]!==o)e.setAttribute(a,MAP[o])}
}
document.documentElement.lang=lang||'id';document.documentElement.dir=lang=='ar'?'rtl':'ltr';
const watch={childList:true,subtree:true,characterData:true};
const tr_=new MutationObserver(()=>{tr_.disconnect();translate(document.body);tr_.observe(document.body,watch)});
translate(document.body);tr_.observe(document.body,watch);
function pickLang(){
  const list=el('div',{id:'langs',style:'display:grid;gap:8px;padding:16px'},...Object.entries(LANGS).map(([k,n])=>el('button',{type:'button',className:'btn'+(k==lang?' primary':''),textContent:n,lang:k,style:'justify-content:center',onclick:()=>{store('calc-lang',k);sessionStorage.setItem('lang-picked','1');location.reload()}})));
  const wrap=el('div',{style:'position:fixed;inset:0;z-index:150;background:var(--bg);display:grid;place-content:center;justify-items:center;gap:12px;overflow:auto;padding:16px'},
    el('section',{className:'card',style:'width:min(380px,90vw)'},el('div',{className:'panel-h'},el('h2',{id:'langs',textContent:'Choose a language · Pilih bahasa'})),list));
  document.body.append(wrap);
}
$('right_')?.remove();
document.querySelector('.right').append(iconBtn('Language','<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3q8 9 0 18M12 3q-8 9 0 18"/>',pickLang));
</script>)HTML";

int main() {
    const auto all = calcs();
    httplib::Server app;
    app.Get("/", [](const httplib::Request&, httplib::Response& res) { res.set_content(PAGE, "text/html; charset=utf-8"); });
    app.Get("/list", [&](const httplib::Request&, httplib::Response& res) {
        json j = json::array();
        for (auto& c : all) j.push_back({{"g", c.group}, {"n", c.name}, {"f", c.fields}});
        res.set_content(j.dump(), "application/json");
    });
    app.Post("/run", [&](const httplib::Request& req, httplib::Response& res) {
        std::string text;
        try {
            json in = json::parse(req.body);
            int id = in.at("id").get<int>();
            V args = in.at("args").get<V>();
            if (id == -1) text = askAI(args.at(0));
            else {
                const Calc& c = all.at(id);
                if (args.size() != c.fields.size()) fail("Missing input");
                text = c.run(args);
            }
        } catch (const std::exception& e) { text = std::string("Error: ") + e.what(); }
        res.set_content(json{{"text", text}}.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });
    app.Post("/debug", [](const httplib::Request& req, httplib::Response& res) {
        // Only this app's own page may run code: check the host and a custom header.
        auto host = req.get_header_value("Host");
        if ((host != "127.0.0.1:" + std::to_string(PORT) && host != "localhost:" + std::to_string(PORT)) || req.get_header_value("X-Calcyulus") != "1") {
            res.status = 403; return;
        }
        try { res.set_content(debugPython(json::parse(req.body).at("code").get<std::string>()), "application/json"); }
        catch (const std::exception& e) { res.set_content(json{{"steps", json::array()}, {"out", ""}, {"error", e.what()}}.dump(), "application/json"); }
    });
    auth::install(app, PORT);
    app.set_default_headers({{"Cache-Control", "no-store"}});
    // Fixed port, so saved history and theme survive restarts; a free port is used if it is taken.
#ifndef _WIN32
    app.set_socket_options([](socket_t sock) { int yes = 1; setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof yes); });
#endif
    PORT = 47800;
    if (!app.bind_to_port("127.0.0.1", PORT)) { app.stop(); PORT = app.bind_to_any_port("127.0.0.1"); }  // stop() resets the failed bind
    if (PORT < 0) { std::cerr << "Could not start the server.\n"; return 1; }
    const std::string url = "http://127.0.0.1:" + std::to_string(PORT);
    std::cout << "Calcyulus v2: " << url << "  (Ctrl+C to quit)" << std::endl;
#ifdef _WIN32
    std::system(("start " + url).c_str());
#elif defined(__APPLE__)
    std::system(("open " + url).c_str());
#else
    std::system(("xdg-open " + url).c_str());
#endif
    app.listen_after_bind();
}
