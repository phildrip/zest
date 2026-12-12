/// Pillar 4: C++20 -> Idiomatic Zig Translation Demo (`geometry_engine.cpp`).
///
/// Exercises:
///   - Class template (`template <typename T> struct Vec2`) -> Zig `comptime` generic
///   - Operator overloading (`+`, `*`, `==`)
///   - Abstract virtual interface (`Shape`) + concrete overrides (`Circle`, `Rect`) -> Zig VTable
///   - RAII destructor (`ScopeAudit`) -> Zig `defer`
///   - STL containers & algorithms (`std::vector`, `std::map`, `std::string`, `std::sort` + lambda)

#include <algorithm>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace geom {

/// Generic 2D vector lowered to a Zig `comptime` generic struct.
template <typename T>
struct Vec2 {
    T x;
    T y;

    Vec2(T x_, T y_) : x(x_), y(y_) {}

    Vec2 operator+(const Vec2& o) const {
        return Vec2{x + o.x, y + o.y};
    }

    Vec2 operator*(T s) const {
        return Vec2{x * s, y * s};
    }

    bool operator==(const Vec2& o) const {
        return x == o.x && y == o.y;
    }

    T dot(const Vec2& o) const {
        return x * o.x + y * o.y;
    }
};

/// RAII audit guard whose destructor updates a side-effect counter on scope exit.
struct ScopeAudit {
    int64_t* counter;
    int64_t delta;

    ScopeAudit(int64_t* c, int64_t d) : counter(c), delta(d) {}

    ~ScopeAudit() {
        *counter += delta;
    }
};

/// Abstract shape interface lowered to an idiomatic Zig VTable interface.
class Shape {
public:
    virtual double area() const = 0;
    virtual void scale(double factor) = 0;
    virtual int64_t tag() const = 0;
    virtual ~Shape() {}
};

class Rect : public Shape {
public:
    double w;
    double h;

    Rect(double w_, double h_) : w(w_), h(h_) {}

    double area() const override {
        return w * h;
    }

    void scale(double factor) override {
        w *= factor;
        h *= factor;
    }

    int64_t tag() const override {
        return 101;
    }
};

class Circle : public Shape {
public:
    double r;

    Circle(double r_) : r(r_) {}

    double area() const override {
        // Exact dyadic approximation (3.125) for bit-exact integer scaling across platforms.
        return 3.125 * r * r;
    }

    void scale(double factor) override {
        r *= factor;
    }

    int64_t tag() const override {
        return 202;
    }
};

static double scale_and_measure(Shape* s, double factor) {
    s->scale(factor);
    return s->area() + static_cast<double>(s->tag());
}

static uint64_t mix64(uint64_t h, uint64_t v) {
    return (h ^ v) * 0x100000001b3ULL;
}

uint64_t run_geometry_demo() {
    uint64_t hash = 0xcbf29ce484222325ULL;

    // 1. Generic template + overloaded operators (+, *, ==)
    Vec2<int64_t> v1(3, 4);
    Vec2<int64_t> v2(5, 12);
    Vec2<int64_t> v3 = (v1 + v2) * 2;
    Vec2<int64_t> expected(16, 32);
    int64_t eq_flag = (v3 == expected) ? 1 : 0;
    hash = mix64(hash, static_cast<uint64_t>(v3.dot(v2) + eq_flag * 1000));

    // 2. Virtual inheritance + dynamic dispatch through Shape*
    Rect rect(4.0, 6.0);
    Circle circ(4.0);
    double m1 = scale_and_measure(&rect, 2.0);
    double m2 = scale_and_measure(&circ, 2.0);
    int64_t geom_score = static_cast<int64_t>((m1 + m2) * 8.0);
    hash = mix64(hash, static_cast<uint64_t>(geom_score));

    // 3. RAII destructor side effect lowered to Zig `defer`
    int64_t audit_total = 0;
    {
        ScopeAudit a1(&audit_total, 17);
        ScopeAudit a2(&audit_total, 25);
        audit_total += 8;
    }
    hash = mix64(hash, static_cast<uint64_t>(audit_total));

    // 4. STL std::vector + std::sort with C++20 lambda comparator
    std::vector<int64_t> weights;
    for (int64_t i = 0; i < 32; ++i) {
        weights.push_back(((i * 37 + 13) % 29) * 10 - i);
    }
    std::sort(weights.begin(), weights.end(), [](int64_t a, int64_t b) {
        return a > b;
    });
    for (size_t i = 0; i < weights.size(); ++i) {
        hash = mix64(hash, static_cast<uint64_t>(weights[i] + static_cast<int64_t>(i)));
    }

    // 5. STL std::map + std::string
    std::map<int, int> histogram;
    for (int k = 0; k < 16; ++k) {
        histogram[k % 5] = histogram[k % 5] + (k * 3 + 1);
    }
    int map_sum = 0;
    for (int k = 0; k < 5; ++k) {
        map_sum += histogram[k] * (k + 1);
    }
    hash = mix64(hash, static_cast<uint64_t>(map_sum));

    std::string label = "zest";
    label += "-cpp20";
    hash = mix64(hash, static_cast<uint64_t>(label.size()));
    for (size_t i = 0; i < label.size(); ++i) {
        hash = mix64(hash, static_cast<uint64_t>(static_cast<unsigned char>(label[i])));
    }

    return hash;
}

}  // namespace geom
