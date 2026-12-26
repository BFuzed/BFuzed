// grammar_build.cpp - validation (undefined rules, left recursion) and assembly of a compiled Grammar.
#include <algorithm>

#include "grammar/grammar_internal.hpp"

namespace bfuzed::grammar {
namespace {
bool is_class_tail(ElemType t) { return t == ElemType::CharAlt || t == ElemType::CharRngUpper; }
bool is_terminal(ElemType t) {
    return t == ElemType::Char || t == ElemType::CharNot || t == ElemType::CharAny || t == ElemType::Token || t == ElemType::TokenNot;
}

// Strongly connected components (iterative Tarjan); returns the component number of every node.
std::vector<uint32_t> components(const std::vector<std::vector<uint32_t>>& adj) {
    const uint32_t n = static_cast<uint32_t>(adj.size());
    constexpr uint32_t kNone = 0xFFFFFFFFu;
    std::vector<uint32_t> index(n, kNone), low(n, 0), comp(n, kNone), next_edge(n, 0);
    std::vector<uint8_t> on_stack(n, 0);
    std::vector<uint32_t> stack, call;
    uint32_t counter = 0, ncomp = 0;
    for (uint32_t root = 0; root < n; ++root) {
        if (index[root] != kNone) continue;
        call.push_back(root);
        index[root] = low[root] = counter++;
        stack.push_back(root);
        on_stack[root] = 1;
        while (!call.empty()) {
            const uint32_t v = call.back();
            if (next_edge[v] < adj[v].size()) {
                const uint32_t w = adj[v][next_edge[v]++];
                if (index[w] == kNone) {
                    index[w] = low[w] = counter++;
                    stack.push_back(w);
                    on_stack[w] = 1;
                    call.push_back(w);
                } else if (on_stack[w]) {
                    low[v] = std::min(low[v], index[w]);
                }
            } else {
                if (low[v] == index[v]) {
                    for (;;) {
                        const uint32_t w = stack.back();
                        stack.pop_back();
                        on_stack[w] = 0;
                        comp[w] = ncomp;
                        if (w == v) break;
                    }
                    ++ncomp;
                }
                call.pop_back();
                if (!call.empty()) low[call.back()] = std::min(low[call.back()], low[v]);
            }
        }
    }
    return comp;
}

struct Edge {
    uint32_t from, to;
};

}  // namespace

std::shared_ptr<const Grammar> GrammarBuilder::build(std::vector<std::vector<Element>> rules, uint32_t root, std::vector<std::string> names,
                                                     bool from_rules, std::string& err) {
    const uint32_t n = static_cast<uint32_t>(rules.size());
    auto name_of = [&](uint32_t id) { return id < names.size() ? names[id] : std::to_string(id); };

    if (from_rules && root >= n) {
        err = "no root rule";
        return nullptr;
    }
    if (root >= n) {   // the root name has an id but was only ever referenced
        err = "undefined rule identifier '" + name_of(root) + "'";
        return nullptr;
    }

    // 1. every rule has a body, every reference points at a rule
    for (uint32_t r = 0; r < n; ++r) {
        const std::vector<Element>& body = rules[r];
        if (body.empty() || (from_rules && body.back().type != ElemType::End)) {
            err = "undefined rule";
            return nullptr;
        }
        for (const Element& e : body) {
            if (e.type == ElemType::RuleRef && e.value >= n) {
                err = "undefined rule identifier '" + name_of(e.value) + "'";
                return nullptr;
            }
        }
    }

    // 2. left recursion
    std::vector<uint8_t> nullable(n, 0);
    for (bool changed = true; changed;) {
        changed = false;
        for (uint32_t r = 0; r < n; ++r) {
            if (nullable[r]) continue;
            bool alt_ok = true, any = false;
            for (const Element& e : rules[r]) {
                if (e.type == ElemType::Alt || e.type == ElemType::End) {
                    if (alt_ok) {
                        any = true;
                        break;
                    }
                    alt_ok = true;
                } else if (e.type == ElemType::RuleRef) {
                    if (!nullable[e.value]) alt_ok = false;
                } else if (!is_class_tail(e.type)) {
                    alt_ok = false;
                }
            }
            if (any) {
                nullable[r] = 1;
                changed = true;
            }
        }
    }
    std::vector<std::vector<uint32_t>> left(n), start(n);
    std::vector<std::vector<Edge>> pushes(n);
    for (uint32_t r = 0; r < n; ++r) {
        const std::vector<Element>& body = rules[r];
        bool descending = true, first = true;
        for (size_t i = 0; i < body.size(); ++i) {
            const Element& e = body[i];
            if (e.type == ElemType::Alt || e.type == ElemType::End) {
                descending = true;
                first = true;
                continue;
            }
            if (is_class_tail(e.type)) continue;
            if (descending) {
                if (e.type == ElemType::RuleRef) {
                    left[r].push_back(e.value);
                    if (first) start[r].push_back(e.value);
                    const ElemType nx = body[i + 1].type;
                    if (nx != ElemType::Alt && nx != ElemType::End) pushes[r].push_back({r, e.value});
                    descending = nullable[e.value] != 0;
                } else if (is_terminal(e.type)) {
                    descending = false;
                }
            }
            first = false;
        }
    }
    const std::vector<uint32_t> left_comp = components(left);
    for (uint32_t r = 0; r < n; ++r) {
        for (const Edge& e : pushes[r]) {
            if (left_comp[e.from] == left_comp[e.to]) {
                err = "left recursion in rule '" + name_of(e.from) + "'";
                return nullptr;
            }
        }
    }
    const std::vector<uint32_t> start_comp = components(start);
    for (uint32_t r = 0; r < n; ++r) {
        for (uint32_t t : start[r]) {
            if (start_comp[r] == start_comp[t]) {
                err = "left recursion in rule '" + name_of(r) + "'";
                return nullptr;
            }
        }
    }

    // assemble
    std::shared_ptr<Grammar> g(new Grammar());
    g->root_ = root;
    g->names_ = from_rules ? std::vector<std::string>() : std::move(names);
    g->rule_start_.reserve(n);
    g->alt_index_.reserve(n + 1);
    for (uint32_t r = 0; r < n; ++r) {
        const uint32_t base = static_cast<uint32_t>(g->elems_.size());
        g->rule_start_.push_back(base);
        g->alt_index_.push_back(static_cast<uint32_t>(g->alt_starts_.size()));
        g->alt_starts_.push_back(base);
        const std::vector<Element>& body = rules[r];
        for (size_t i = 0; i < body.size(); ++i) {
            g->elems_.push_back(body[i]);
            if (body[i].type == ElemType::Alt) g->alt_starts_.push_back(base + static_cast<uint32_t>(i) + 1);
        }
    }
    g->alt_index_.push_back(static_cast<uint32_t>(g->alt_starts_.size()));
    return g;
}

std::shared_ptr<const Grammar> Grammar::parse(std::string_view text, std::string& err) { return parse(text, err, ParseOptions{}); }

std::shared_ptr<const Grammar> Grammar::parse(std::string_view text, std::string& err, const ParseOptions& options) {
    ParsedRules parsed;
    std::string msg;
    if (!parse_gbnf_text(text, options, parsed, msg)) {
        err = "grammar: " + msg;
        return nullptr;
    }
    if (!parsed.has_root) {
        err = "grammar: no " + options.root + " rule";
        return nullptr;
    }
    auto g = GrammarBuilder::build(std::move(parsed.rules), parsed.root, std::move(parsed.names), false, msg);
    if (!g) err = "grammar: " + msg;
    return g;
}

std::shared_ptr<const Grammar> Grammar::from_rules(const std::vector<std::vector<Element>>& rules, uint32_t root, std::string& err) {
    std::string msg;
    auto g = GrammarBuilder::build(rules, root, {}, true, msg);
    if (!g) err = "grammar: " + msg;
    return g;
}

}  // namespace bfuzed::grammar
