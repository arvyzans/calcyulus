// ai.hpp - local AI for Calcyulus. Free, no API key, no account.
// Engine: Ollama (MIT). Model: Qwen3 4B (Apache 2.0).
// Install once: get Ollama from ollama.com, then run:  ollama pull qwen3:4b
// Include after httplib.h, json.hpp and fail().
#pragma once
#include <string>

const char* const AI_MODEL = "qwen3:4b";

std::string askAI(const std::string& q) {
    httplib::Client cli("localhost", 11434);
    cli.set_read_timeout(300, 0);
    nlohmann::json body = {{"model", AI_MODEL}, {"stream", false}, {"think", false},
        {"messages", nlohmann::json::array({{{"role", "user"}, {"content", q}}})}};
    auto r = cli.Post("/api/chat", body.dump(), "application/json");
    if (!r) fail("Cannot reach Ollama. Open the Ollama app.");
    if (r->status != 200) fail(std::string("Ollama error. Update Ollama, then run: ollama pull ") + AI_MODEL);
    return nlohmann::json::parse(r->body)["message"]["content"].get<std::string>();
}
