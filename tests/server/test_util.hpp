// Minimal assertion harness shared by the local (no-network) unit tests.
#pragma once

#include <atomic>
#include <iostream>
#include <string>

namespace testutil {

struct Counter {
    std::atomic<int> failures{0};
    std::atomic<int> checks{0};
};

inline Counter& counter() {
    static Counter c;
    return c;
}

inline void check(bool cond, const std::string& label, const char* file, int line) {
    Counter& c = counter();
    ++c.checks;
    if (!cond) {
        ++c.failures;
        std::cerr << "FAIL " << file << ":" << line << " - " << label << "\n";
    }
}

inline int report(const char* name) {
    Counter& c = counter();
    if (c.failures == 0) {
        std::cout << "PASS " << name << " (" << c.checks << " checks)\n";
        return 0;
    }
    std::cerr << "FAIL " << name << " (" << c.failures << "/" << c.checks << " checks failed)\n";
    return 1;
}

} // namespace testutil

#define CHECK(cond) testutil::check((cond), #cond, __FILE__, __LINE__)
#define CHECK_MSG(cond, msg) testutil::check((cond), (msg), __FILE__, __LINE__)
