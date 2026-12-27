// auth.hpp - local accounts for Calcyulus.
// Passwords: PBKDF2-HMAC-SHA256 with a random salt. Saved data: ChaCha20 + HMAC-SHA256.
// Files live in ~/.calcyulus, readable only by your macOS/Linux user.
// Include after httplib.h and json.hpp.
#pragma once
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <mutex>
#include <random>
#include <string>
#ifndef _WIN32
#include <sys/stat.h>
#else
#include <direct.h>
#endif

namespace auth {
using json = nlohmann::json;
using Bytes = std::string;
const int ITERATIONS = 200000, IDLE_SECONDS = 15 * 60;

inline uint32_t rotr(uint32_t x, int n) { return x >> n | x << (32 - n); }
inline Bytes sha256(const Bytes& in) {
    static const uint32_t K[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
    uint32_t h[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    Bytes m = in; m += '\x80';
    while (m.size() % 64 != 56) m += '\0';
    uint64_t bits = uint64_t(in.size()) * 8;
    for (int i = 7; i >= 0; --i) m += char(bits >> (8 * i));
    for (size_t p = 0; p < m.size(); p += 64) {
        uint32_t w[64], v[8];
        for (int i = 0; i < 16; ++i) { w[i] = 0; for (int j = 0; j < 4; ++j) w[i] = w[i] << 8 | uint8_t(m[p + 4 * i + j]); }
        for (int i = 16; i < 64; ++i) w[i] = w[i-16] + (rotr(w[i-15],7) ^ rotr(w[i-15],18) ^ (w[i-15] >> 3)) + w[i-7] + (rotr(w[i-2],17) ^ rotr(w[i-2],19) ^ (w[i-2] >> 10));
        for (int i = 0; i < 8; ++i) v[i] = h[i];
        for (int i = 0; i < 64; ++i) {
            uint32_t t1 = v[7] + (rotr(v[4],6) ^ rotr(v[4],11) ^ rotr(v[4],25)) + ((v[4] & v[5]) ^ (~v[4] & v[6])) + K[i] + w[i];
            uint32_t t2 = (rotr(v[0],2) ^ rotr(v[0],13) ^ rotr(v[0],22)) + ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
            for (int j = 7; j > 0; --j) v[j] = v[j-1];
            v[4] += t1; v[0] = t1 + t2;
        }
        for (int i = 0; i < 8; ++i) h[i] += v[i];
    }
    Bytes out;
    for (uint32_t x : h) for (int i = 3; i >= 0; --i) out += char(x >> (8 * i));
    return out;
}
inline Bytes hmac(Bytes key, const Bytes& msg) {
    if (key.size() > 64) key = sha256(key);
    key.resize(64, '\0');
    Bytes in = key, out = key;
    for (int i = 0; i < 64; ++i) { in[i] ^= 0x36; out[i] ^= 0x5c; }
    return sha256(out + sha256(in + msg));
}
inline Bytes pbkdf2(const Bytes& password, const Bytes& salt, int rounds) {
    Bytes u = hmac(password, salt + Bytes("\0\0\0\1", 4)), t = u;
    for (int i = 1; i < rounds; ++i) { u = hmac(password, u); for (int j = 0; j < 32; ++j) t[j] ^= u[j]; }
    return t;
}
// ChaCha20 (RFC 8439). The same call encrypts and decrypts.
inline Bytes chacha(const Bytes& key, const Bytes& nonce, Bytes data, uint32_t counter = 1) {
    auto word = [](const Bytes& s, int i) { uint32_t x = 0; for (int j = 3; j >= 0; --j) x = x << 8 | uint8_t(s[i + j]); return x; };
    uint32_t st[16] = {0x61707865, 0x3320646e, 0x79622d32, 0x6b206574};
    for (int i = 0; i < 8; ++i) st[4 + i] = word(key, 4 * i);
    for (int i = 0; i < 3; ++i) st[13 + i] = word(nonce, 4 * i);
    for (size_t p = 0; p < data.size(); p += 64) {
        st[12] = counter++;
        uint32_t x[16];
        for (int i = 0; i < 16; ++i) x[i] = st[i];
        auto q = [&](int a, int b, int c, int d) {
            auto r = [](uint32_t v, int n) { return v << n | v >> (32 - n); };
            x[a] += x[b]; x[d] = r(x[d] ^ x[a], 16); x[c] += x[d]; x[b] = r(x[b] ^ x[c], 12);
            x[a] += x[b]; x[d] = r(x[d] ^ x[a], 8);  x[c] += x[d]; x[b] = r(x[b] ^ x[c], 7);
        };
        for (int i = 0; i < 10; ++i) { q(0,4,8,12); q(1,5,9,13); q(2,6,10,14); q(3,7,11,15); q(0,5,10,15); q(1,6,11,12); q(2,7,8,13); q(3,4,9,14); }
        for (size_t i = 0; i < 64 && p + i < data.size(); ++i) data[p + i] ^= char((x[i / 4] + st[i / 4]) >> (8 * (i % 4)));
    }
    return data;
}
inline Bytes randomBytes(size_t n) {
    Bytes b(n, '\0');
    std::ifstream f("/dev/urandom", std::ios::binary);
    if (f.read(&b[0], n)) return b;
    std::random_device rd;  // Windows
    for (auto& c : b) c = char(rd());
    return b;
}
inline std::string hex(const Bytes& b) {
    std::string s; const char* d = "0123456789abcdef";
    for (unsigned char c : b) { s += d[c >> 4]; s += d[c & 15]; }
    return s;
}
inline Bytes unhex(const std::string& s) {
    Bytes b;
    for (size_t i = 0; i + 1 < s.size(); i += 2) b += char(std::stoi(s.substr(i, 2), nullptr, 16));
    return b;
}
inline bool same(const Bytes& a, const Bytes& b) {  // constant time
    if (a.size() != b.size()) return false;
    unsigned char d = 0; for (size_t i = 0; i < a.size(); ++i) d |= a[i] ^ b[i];
    return d == 0;
}
inline std::string folder() {
    const char* home = std::getenv("HOME");
#ifdef _WIN32
    if (!home) home = std::getenv("USERPROFILE");
#endif
    std::string dir = std::string(home ? home : ".") + "/.calcyulus";
#ifdef _WIN32
    _mkdir(dir.c_str());
#else
    mkdir(dir.c_str(), 0700); chmod(dir.c_str(), 0700);
#endif
    return dir;
}
inline json readFile(const std::string& path) {
    std::ifstream f(path);
    if (!f) return json::object();
    return json::parse(f);  // a damaged file is an error, never silently replaced
}
inline void writeFile(const std::string& path, const json& j) {
    const std::string tmp = path + ".tmp";
    { std::ofstream f(tmp, std::ios::trunc);
#ifndef _WIN32
      chmod(tmp.c_str(), 0600);
#endif
      f << j.dump(); f.close();
      if (!f) throw std::runtime_error("Could not save to disk"); }
#ifdef _WIN32
    std::remove(path.c_str());
#endif
    if (std::rename(tmp.c_str(), path.c_str()) != 0) throw std::runtime_error("Could not save to disk");
}

using Clock = std::chrono::steady_clock;
struct Session { std::string name; Bytes enc, mac; Clock::time_point used; };
inline std::map<std::string, Session> sessions;
inline std::map<std::string, std::pair<int, Clock::time_point>> failures;
inline std::mutex lock;

inline std::string token(const httplib::Request& req) {
    const std::string c = req.get_header_value("Cookie");
    size_t p = c.find("calc_session=");
    return p == std::string::npos ? "" : c.substr(p + 13, 64);
}
// Copies the session of this request into s. Idle sessions expire.
inline bool signedIn(const httplib::Request& req, Session& s) {
    std::lock_guard<std::mutex> g(lock);
    auto it = sessions.find(token(req));
    if (it == sessions.end()) return false;
    if (Clock::now() - it->second.used > std::chrono::seconds(IDLE_SECONDS)) { sessions.erase(it); return false; }
    it->second.used = Clock::now(); s = it->second; return true;
}
inline void reply(httplib::Response& res, int status, const json& j) {
    res.status = status; res.set_content(j.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
}
inline void account(const httplib::Request& req, httplib::Response& res, bool creating) {
    try {
        json in = json::parse(req.body);
        std::string name = in.at("name").get<std::string>(), pass = in.at("password").get<std::string>();
        if (name.size() < 3 || name.size() > 32 || name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-") != std::string::npos)
            return reply(res, 400, {{"error", "Nama pengguna 3-32 karakter: huruf, angka, titik, - atau _"}});
        if (creating && pass.size() < 8) return reply(res, 400, {{"error", "Kata sandi minimal 8 karakter"}});
        if (pass.size() > 200) return reply(res, 400, {{"error", "Kata sandi terlalu panjang"}});
        for (auto& c : name) if (c >= 'A' && c <= 'Z') c += 32;
        std::lock_guard<std::mutex> g(lock);  // one password check at a time
        auto& f = failures[name];
        if (!creating && f.first >= 5 && Clock::now() - f.second < std::chrono::seconds(60))
            return reply(res, 429, {{"error", "Terlalu banyak percobaan. Tunggu 1 menit."}});
        const std::string file = folder() + "/users.json";
        json users = readFile(file);
        const bool exists = users.contains(name);
        if (creating && exists) return reply(res, 409, {{"error", "Nama pengguna sudah dipakai"}});
        const Bytes salt = exists ? unhex(users[name]["salt"]) : randomBytes(16);
        const Bytes master = pbkdf2(pass, salt, exists ? users[name]["rounds"].get<int>() : ITERATIONS);
        if (creating) {
            users[name] = {{"salt", hex(salt)}, {"rounds", ITERATIONS}, {"check", hex(hmac(master, "check"))}};
            writeFile(file, users);
        } else if (!exists || !same(hmac(master, "check"), unhex(users[name]["check"]))) {
            f = {f.first + 1, Clock::now()};
            return reply(res, 401, {{"error", "Nama pengguna atau kata sandi salah"}});
        }
        f.first = 0;
        const std::string t = hex(randomBytes(32));
        sessions[t] = {name, hmac(master, "encrypt"), hmac(master, "sign"), Clock::now()};
        res.set_header("Set-Cookie", "calc_session=" + t + "; HttpOnly; SameSite=Strict; Path=/");
        reply(res, 200, {{"ok", true}});
    } catch (const std::exception& e) { reply(res, 400, {{"error", e.what()}}); }
}
inline std::string vaultFile(const std::string& name) { return folder() + "/" + hex(name) + ".vault"; }

// Adds the account routes and blocks everything private without a session.
inline void install(httplib::Server& app, const int& port) {
    app.set_payload_max_length(8 * 1024 * 1024);
    app.set_pre_routing_handler([&port](const httplib::Request& req, httplib::Response& res) {
        const std::string host = req.get_header_value("Host");
        const bool local = host == "127.0.0.1:" + std::to_string(port) || host == "localhost:" + std::to_string(port);
        if (!local || (req.method != "GET" && req.get_header_value("X-Calcyulus") != "1")) {
            reply(res, 403, {{"error", "Forbidden"}}); return httplib::Server::HandlerResponse::Handled; }
        Session s;
        if ((req.path == "/run" || req.path == "/debug" || req.path == "/vault") && !signedIn(req, s)) {
            reply(res, 401, {{"error", "Silakan masuk dulu"}, {"text", "Error: Silakan masuk dulu"}}); return httplib::Server::HandlerResponse::Handled; }
        return httplib::Server::HandlerResponse::Unhandled;
    });
    app.Post("/register", [](const httplib::Request& q, httplib::Response& r) { account(q, r, true); });
    app.Post("/login", [](const httplib::Request& q, httplib::Response& r) { account(q, r, false); });
    app.Post("/logout", [](const httplib::Request& q, httplib::Response& r) {
        { std::lock_guard<std::mutex> g(lock); sessions.erase(token(q)); }
        reply(r, 200, {{"ok", true}});
    });
    app.Get("/vault", [](const httplib::Request& q, httplib::Response& r) {
        Session s; if (!signedIn(q, s)) return reply(r, 401, {{"error", "Silakan masuk dulu"}});
        try {
            std::lock_guard<std::mutex> g(lock);
            json v = readFile(vaultFile(s.name));
            if (v.empty()) return reply(r, 200, {{"data", ""}});
            Bytes nonce = unhex(v.at("nonce")), sealed = unhex(v.at("data"));
            if (!same(hmac(s.mac, nonce + sealed), unhex(v.at("tag")))) return reply(r, 500, {{"error", "File data rusak atau sudah diubah"}});
            reply(r, 200, {{"data", chacha(s.enc, nonce, sealed)}});
        } catch (const std::exception& e) { reply(r, 500, {{"error", e.what()}}); }
    });
    app.Post("/vault", [](const httplib::Request& q, httplib::Response& r) {
        Session s; if (!signedIn(q, s)) return reply(r, 401, {{"error", "Silakan masuk dulu"}});
        try {
            std::lock_guard<std::mutex> g(lock);
            Bytes nonce = randomBytes(12), sealed = chacha(s.enc, nonce, q.body);
            writeFile(vaultFile(s.name), {{"nonce", hex(nonce)}, {"data", hex(sealed)}, {"tag", hex(hmac(s.mac, nonce + sealed))}});
            reply(r, 200, {{"ok", true}});
        } catch (const std::exception& e) { reply(r, 500, {{"error", e.what()}}); }
    });
}
}  // namespace auth