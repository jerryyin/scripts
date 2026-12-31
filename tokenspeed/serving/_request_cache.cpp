// Streaming backend of _request_device for the v1 two-full-group journal.
// One process per scheduler. Never serialize a content tag.
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

using U = unsigned long long;
using Tag = std::array<U, 2>;
struct Hash {
    size_t operator()(const Tag& t) const { return t[0] ^ t[1]; }
};

static U seq;
static void check(bool ok, const char* what) {
    if (!ok) {
        std::cerr << "journal row " << seq << ": " << what << '\n';
        std::exit(2);
    }
}

struct Page {
    unsigned live = 0, ever = 0, pins = 0;
    U first = 0;
    bool ready = false;
};
struct Block {
    int group, parent, slot, refs = 1;
    Page* page = nullptr;
    unsigned bit = 0;
};
struct Probe {
    int hit = 0, prior = 0, ready = 0, ever = 0, full = 0, one = 0, two = 0, pinned = 0;
    std::vector<int> missing;
};
struct Request {
    int length = 0, bound = 0, estimate = 0;
    U equal = 0;
    bool waiting = true, admitted = false, looked = false;
    std::vector<Page*> pages;
    Probe lookup;

    // Called on the probe header, before walk, candidate, mask, hit or claim records.
    Probe predict(int cap, U id) const {
        check(int(pages.size()) == length / 256, "missing page");
        Probe p;
        unsigned live = 63, ever = 63;
        bool prior = true, ready = true;
        int n = 0;
        for (auto page : pages) {
            n += 256;
            live &= page->live;
            ever &= page->ever;
            prior &= page->first != id;
            ready &= page->ready;
            if (live == 63) p.full = n;
            if (n > cap) continue;
            if (prior) p.prior = n;
            if (ready) p.ready = n;
            if (ever == 63) p.ever = n;
            if ((live & 3) == 3) p.one = n;
            if ((live & 60) == 60) p.two = n;
            if (live == 63) {
                p.hit = n;
                if (page->pins) p.pinned += 256;
            }
            p.missing.push_back(((live & 3) != 3 ? 2 : 0) | ((live & 60) != 60 ? 4 : 0));
        }
        return p;
    }
};

static U number(const char*& s, const char* end) {
    check(s < end, "short record");
    bool neg = *s == '-';
    U v;
    auto r = std::from_chars(s + neg, end, v);
    check(r.ec == std::errc{} && (r.ptr == end || *r.ptr == ' '), "integer");
    s = r.ptr;
    if (s < end) {
        ++s;
        check(s < end, "trailing space");
    }
    return neg ? -v : v;
}

int main(int argc, char** argv) {
    check(argc == 8, "supply PID slots budget width chunk window0 window3");
    auto positive = [](std::string_view arg) {
        int value;
        auto end = arg.data() + arg.size();
        auto r = std::from_chars(arg.data(), end, value);
        check(r.ec == std::errc{} && r.ptr == end && value > 0, "expected positive integer");
        return value;
    };
    const U pid = positive(argv[1]), slots = positive(argv[2]), budget = positive(argv[3]);
    const U width = positive(argv[4]), chunk = positive(argv[5]);
    const int windows[] = {positive(argv[6]), 0, 0, positive(argv[7])};
    const int replay = std::max(windows[0], windows[3]);
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::unordered_map<Tag, Page, Hash> pages;
    std::unordered_map<U, Block> blocks;
    std::unordered_map<U, Request> requests;
    std::map<std::string, U> counts;
    const std::map<std::string_view, int> widths = {
        {"empty",15},{"group",11},{"submit",3},{"page",3},{"end",3},{"ready",3},
        {"plan",5},{"eligible",11},{"allowed",1},{"offer",5},{"prefill",6},{"first",5},
        {"estimate",1},{"lookup",2},{"walk",3},{"try",1},{"check",2},{"missing",3},
        {"hit",3},{"chunk",3},{"fit",5},{"admit",4},{"scheduled",3},{"reject",1},
        {"batch",2},{"row",5},{"decode",2},{"result",2},{"finish",1},{"abort",1},
        {"settle",1},{"alloc",4},{"refs",2},{"publish",8},{"reuse",1},{"touch",3},
        {"dedup",2},{"move",2},{"victim",14},{"evict",1},{"remove",1},{"close",0},
        {"diverge",3},{"tail",3}
    };
    auto block = [&](U gen) -> Block& {
        auto it = blocks.find(gen);
        check(it != blocks.end(), "unknown generation");
        return it->second;
    };
    bool closed = false, estimate = false, batch = false;
    U generation = 0, probing = 0, pending = 0, plans = 0, demand = 0;
    U rows = 0, pos = 0, prompts = 0;
    std::array<U,3> victim{};
    bool chosen = false;
    // Request tables own strong references. Subtract the index's single
    // owner, retaining all other owners as an upper bound on live parents.
    std::vector<int> owners;
    U active = 0;
    auto change = [&](int parent, int delta) {
        check(parent>0 && size_t(parent)<owners.size(), "parent location");
        int& n = owners[parent];
        if (!n) ++active;
        n += delta;
        check(n>=0, "parent reference underflow");
        if (!n) --active;
    };
    std::string line;
    while (std::getline(std::cin, line)) {
        ++seq;
        const char* s = line.data();
        const char* end = s + line.size();
        check(!closed && !std::cin.eof() && number(s,end) == seq, "sequence or termination");
        U id = number(s,end);
        auto start = s;
        while (s < end && *s != ' ') ++s;
        std::string_view e(start, s-start);
        auto w = widths.find(e);
        check(w != widths.end(), "unsupported event");
        U a[15]{};
        for (int j=0; j<w->second; ++j) {
            if (!j && s < end) ++s;
            a[j] = number(s,end);
        }
        check(s == end, "field count");
        ++counts[std::string(e)];
        if (seq == 1) {
            check(!id && e=="empty" && a[0]==1 && a[1]==pid && a[4]==256 &&
                  !a[5] && a[6]==slots && a[7]==slots && a[8]==budget && !a[9] && a[10]==width &&
                  a[11]==4 && a[12]==chunk && !a[13] && !a[14], "unsupported opening");
            owners.resize(a[3]+1);
            counts["parents"] = a[3];
        } else if (seq <= 5) {
            static const U kinds[]={1,0,0,1}, sizes[]={64,128,64,2};
            U g = seq-2;
            check(!id && e=="group" && a[0]==g && a[1]==kinds[g] && a[2]==sizes[g] &&
                  a[3] && a[4] && a[5]==1 && a[6]==U(windows[g]) && !a[7] && a[8]==kinds[g] &&
                  a[9]==1 && !a[10], "unsupported group");
        } else if (e=="empty" || e=="group") {
            check(false,"duplicate metadata");
        } else if (e=="alloc") {
            check(a[0]>generation && a[1]<4, "allocation order");
            generation = a[0];
            change(a[2],1);
            blocks.emplace(generation, Block{int(a[1]),int(a[2]),int(a[3])});
        } else if (e=="refs") {
            auto& b = block(a[0]);
            check(a[1]==U(b.refs+1) || a[1]==U(b.refs-1), "reference transition");
            change(b.parent,int(a[1])-b.refs);
            b.refs = a[1];
            if (b.page) {
                check(b.refs>0, "freed indexed block");
                if (b.refs>1) b.page->pins |= b.bit;
                else {
                    b.page->pins &= ~b.bit;
                    ++counts["unpin"];
                }
            }
            if (!b.refs) {
                blocks.erase(a[0]);
                ++counts["free"];
            }
        } else if (e=="publish") {
            auto& b = block(a[0]);
            check(!b.page && U(b.group)==a[1] && (b.group==1 || b.group==2) &&
                  a[2] < (b.group==1 ? 2 : 4), "publication geometry");
            auto& p = pages[{a[6],a[7]}];
            change(b.parent,-1);
            b.page = &p;
            b.bit = 1u << (a[2] + (b.group==1 ? 0 : 2));
            check(!(p.live & b.bit), "duplicate live key");
            p.ever |= b.bit;
            p.live |= b.bit;
            if (b.refs>1) p.pins |= b.bit;
        } else if (e=="move") {
            auto& old = block(a[0]);
            auto& to = block(a[1]);
            check(old.page && !to.page && old.group==to.group, "move");
            to.page = old.page;
            to.bit = old.bit;
            change(old.parent,1);
            change(to.parent,-1);
            old.page = nullptr;
            if (to.refs>1) to.page->pins |= to.bit;
            else to.page->pins &= ~to.bit;
        } else if (e=="victim") {
            check(!chosen && !pending, "overlapping victim");
            chosen = true;
            victim = {a[0],a[1],a[2]};
            for (int j=0;j<9;++j) if (a[j+3]) ++counts["cause"+std::to_string(j)];
        } else if (e=="evict") {
            auto& b = block(a[0]);
            check(chosen && b.page && b.refs==1 &&
                  victim==std::array<U,3>{U(b.group),U(b.parent),U(b.slot)}, "victim pin or location");
            chosen = false;
            pending = a[0];
        } else if (e=="remove") {
            auto& b = block(a[0]);
            check(b.page && (!pending || pending==a[0]), "removal");
            if (b.refs>1) ++counts["removed_pinned"];
            pending = 0;
            b.page->live &= ~b.bit;
            b.page->pins &= ~b.bit;
            change(b.parent,1);
            b.page = nullptr;
        } else if (e=="reuse" || e=="touch" || e=="dedup") {
            check(block(a[e=="dedup"]).page, "unpublished reference");
        } else if (e=="submit") {
            check(id && !requests.count(id) && a[0]>0 && a[2]==std::min(a[1],a[0]-1), "submission");
            auto& r = requests[id];
            r.length = a[0];
            r.bound = a[2];
            ++demand;
            std::cout << "s " << id << ' ' << a[0] << '\n';
        } else if (e=="page" || e=="end" || e=="ready") {
            auto& p = pages[{a[1],a[2]}];
            if (e=="ready") p.ready = true;
            else {
                auto& r = requests.at(id);
                if (!p.first) p.first = id;
                if (e=="page") {
                    check(a[0]==256*(r.pages.size()+1) && a[0]<=U(r.length), "page order");
                    r.pages.push_back(&p);
                } else check(a[0]==U(r.length) && a[0]%256, "end");
                if (a[0]==U(r.length)) r.equal = p.first;
            }
        } else if (e=="lookup" || e=="estimate") {
            auto& r = requests.at(id);
            estimate = e=="estimate";
            U cap = estimate ? r.bound : std::min(U(r.bound),a[0]);
            check(!probing && r.equal && a[!estimate]==cap, "probe bound");
            probing = id;
            r.lookup = r.predict(cap,id);
            r.looked = !estimate;
            if (estimate) r.estimate = r.lookup.hit;
            else if (cap<U(r.bound)) ++counts["restricted"];
        } else if (e=="tail") {
            check(false,"partial boundary requires additional candidate identity");
        } else if (e=="missing") {
            check(probing==id && id && a[1] && a[0]>=a[1] && !(a[1]%256), "mask range");
            auto& m = requests.at(id).lookup.missing;
            check(a[0]==256*m.size(), "mask order");
            while (256*m.size()>=a[1]) {
                check(U(m.back())==a[2], "prior index disagrees with group mask");
                m.pop_back();
                ++counts["boundaries"];
            }
        } else if (e=="hit") {
            auto& p = requests.at(id).lookup;
            check(probing==id && id && p.missing.empty() && a[0]==U(p.hit), "predicted hit");
            probing = 0;
        } else if (e=="admit") {
            auto& r = requests.at(id);
            auto& p = r.lookup;
            check(!probing && r.looked && !r.admitted && U(p.hit)==a[0] &&
                  a[1]==U(std::min(replay,p.hit)), "claim or replay");
            r.admitted = true;
            std::cout << "a " << id << ' ' << r.equal << ' ' << r.estimate << ' ' << p.hit << ' '
                      << p.prior << ' ' << p.ready << ' ' << p.ever << ' ' << p.full << ' '
                      << p.one << ' ' << p.two << ' ' << p.pinned << '\n';
        } else if (e=="scheduled" || e=="abort" || e=="finish") {
            auto& r = requests.at(id);
            if (r.waiting && (e!="scheduled" || !a[1])) {
                r.waiting = false;
                --demand;
            }
        } else if (e=="plan") {
            check(!id && pos==rows && a[0]<=1, "plan");
            check(active + a[4] < owners.size(), "more live parents than occupied");
            counts["max_active_bound"] = std::max(counts["max_active_bound"],active);
            if (active*10 > (owners.size()-1)*9) ++counts["possible_pressure"];
            ++plans;
            batch = false;
            std::cout << "p " << a[0] << ' ' << demand << ' ' << a[3] << '\n';
        } else if (e=="batch") {
            check(plans && !batch && a[0] && a[1]<=a[0], "batch");
            batch = true;
            pos = 0;
            rows = a[0];
            prompts = a[1];
            std::cout << "b " << rows << ' ' << prompts << '\n';
        } else if (e=="row") {
            check(pos<rows && pos==a[0] && requests.at(id).admitted &&
                  (pos<prompts || (a[2]==U(-1) && !a[3])), "batch row");
            ++pos;
            std::cout << "r " << id << ' ' << a[1] << ' ' << int(a[2]) << ' ' << a[3] << '\n';
        } else if (e=="allowed" && !a[0]) ++counts["denied"];
        else if (e=="reject") ++counts["reject"+std::to_string(a[0])];
        else if (e=="fit" && !a[0]) ++counts["short"];
        else if (e=="close") {
            check(!id && pos==rows && !probing && !pending && !chosen, "unresolved journal");
            closed = true;
        }
    }
    check(closed && std::cin.eof(), "missing close");
    for (auto& [key,value] : counts) std::cout << "c " << key << ' ' << value << '\n';
    std::cout << "z " << seq << '\n';
    return std::cout.flush() ? 0 : 2;
}
