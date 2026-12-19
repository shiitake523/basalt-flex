// P8-1 A/B gate micro-benchmark: the command format, the one-buffer state machine and the off-by-default gate.
#include "hostreg_bench.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::program::serve::hostreg_bench;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    const uint64_t file = 20ull << 30;
    Command c;
    std::string err;
    // the gate: only the flag at exactly 1 with a directory
    CHECK(!requested(0.0, "C:\\x"));
    CHECK(!requested(2.0, "C:\\x"));
    CHECK(!requested(1.0, nullptr));
    CHECK(!requested(1.0, ""));
    CHECK(requested(1.0, "C:\\x"));
    std::puts("gate: off unless --exp hostreg_bench=1 and a directory");
    // good commands
    CHECK(parse_command("seq=1 op=noop width_mib=64 noop_us=25000", file, c, err) && c.op == Op::Noop &&
          c.noop_us == 25000 && c.width_mib == 64);
    CHECK(parse_command("op=alloc_free seq=2 width_mib=128\r\n", file, c, err) && c.op == Op::AllocFree && c.seq == 2);
    CHECK(parse_command("seq=3 op=alloc_read_free width_mib=256 off=4096", file, c, err) && c.off == 4096);
    CHECK(parse_command("seq=4 op=combo width_mib=64 off=8192", file, c, err) && c.op == Op::Combo);
    for (const char* op : {"prep", "register", "unregister", "free"})
        CHECK(parse_command(std::string("seq=5 op=") + op + " width_mib=64", file, c, err));
    CHECK(parse_command("seq=6 op=quit", file, c, err) && c.op == Op::Quit);
    // bad commands
    for (const char* bad : {"", "seq=0 op=noop width_mib=64 noop_us=1", "seq=1 op=noop width_mib=96 noop_us=1",
                            "seq=1 op=noop width_mib=64", "seq=1 op=noop width_mib=64 noop_us=500001",
                            "seq=1 op=alloc_read_free width_mib=64", "seq=1 op=alloc_read_free width_mib=64 off=100",
                            "seq=1 op=alloc_free width_mib=64 off=4096", "seq=1 op=alloc_free width_mib=64 noop_us=1",
                            "seq=1 op=register width_mib=64 width_mib=64", "seq=1 op=fly width_mib=64",
                            "seq=1 op=quit width_mib=64", "seq=1 width_mib=64", "op=prep width_mib=64",
                            "seq=1 op=prep width_mib=64 extra=1", "seq=1 op=prep width_mib=64 junk",
                            "seq=-1 op=prep width_mib=64", "seq=1 op=prep width_mib=64x"})
        CHECK(!parse_command(bad, file, c, err));
    // the read must stay inside the file
    CHECK(parse_command("seq=1 op=alloc_read_free width_mib=64 off=" + std::to_string(file - (64ull << 20)), file, c, err));
    CHECK(!parse_command("seq=1 op=alloc_read_free width_mib=64 off=" + std::to_string(file - (64ull << 20) + 4096),
                         file, c, err));
    CHECK(!parse_command("seq=1 op=combo width_mib=256 off=0", 128ull << 20, c, err));
    std::puts("format: every key once, widths 64/128/256, page-aligned reads inside the file, noop <= 0.5 s");
    // B-0a read keys: all four or none, reading ops only, bounded
    CHECK(parse_command("seq=1 op=alloc_read_free width_mib=64 off=0", file, c, err) && !c.rd.paced());
    CHECK(parse_command("seq=1 op=alloc_read_free width_mib=256 off=0 rthreads=2 chunk_mib=16 gap_us=2000 prio=2",
                        file, c, err) && c.rd.paced() && c.rd.threads == 2 && c.rd.chunk_mib == 16 &&
          c.rd.gap_us == 2000 && c.rd.prio == 2);
    CHECK(parse_command("seq=1 op=combo width_mib=64 off=0 prio=0 gap_us=0 chunk_mib=64 rthreads=8", file, c, err) &&
          c.rd.threads == 8 && c.rd.chunk_mib == 64);
    CHECK(chunks_per_thread(256, c.rd) == 1);
    for (const char* bad : {"seq=1 op=alloc_read_free width_mib=64 off=0 rthreads=2",                       // partial
                            "seq=1 op=alloc_read_free width_mib=64 off=0 rthreads=2 chunk_mib=16 gap_us=0",  // partial
                            "seq=1 op=alloc_free width_mib=64 rthreads=1 chunk_mib=16 gap_us=0 prio=0",      // not a read
                            "seq=1 op=noop width_mib=64 noop_us=1 rthreads=1 chunk_mib=16 gap_us=0 prio=0",
                            "seq=1 op=quit rthreads=1 chunk_mib=16 gap_us=0 prio=0",
                            "seq=1 op=alloc_read_free width_mib=64 off=0 rthreads=0 chunk_mib=16 gap_us=0 prio=0",
                            "seq=1 op=alloc_read_free width_mib=64 off=0 rthreads=9 chunk_mib=16 gap_us=0 prio=0",
                            "seq=1 op=alloc_read_free width_mib=64 off=0 rthreads=1 chunk_mib=3 gap_us=0 prio=0",
                            "seq=1 op=alloc_read_free width_mib=64 off=0 rthreads=1 chunk_mib=128 gap_us=0 prio=0",
                            "seq=1 op=alloc_read_free width_mib=64 off=0 rthreads=1 chunk_mib=16 gap_us=50001 prio=0",
                            "seq=1 op=alloc_read_free width_mib=64 off=0 rthreads=1 chunk_mib=16 gap_us=0 prio=3",
                            "seq=1 op=alloc_read_free width_mib=64 off=0 rthreads=1 chunk_mib=16 gap_us=0 prio=0 prio=0",
                            // 256 chunks of 1 MiB on one reader with 10 ms pauses: 2.56 s of pauses, over the 2 s bound
                            "seq=1 op=alloc_read_free width_mib=256 off=0 rthreads=1 chunk_mib=1 gap_us=10000 prio=0"})
        CHECK(!parse_command(bad, file, c, err));
    CHECK(parse_command("seq=1 op=alloc_read_free width_mib=256 off=0 rthreads=2 chunk_mib=1 gap_us=15000 prio=1",
                        file, c, err) && chunks_per_thread(256, c.rd) == 128);   // 1.92 s of pauses per reader
    std::puts("read keys: all four or none, reading ops, 1..8 threads, 1..64 MiB chunks, pauses bounded");
    // the state machine
    State s;
    auto cmd = [](Op op, uint64_t w) { Command x; x.seq = 1; x.op = op; x.width_mib = w; return x; };
    CHECK(allowed(s, cmd(Op::Noop, 64), err) && allowed(s, cmd(Op::AllocFree, 64), err));
    CHECK(!allowed(s, cmd(Op::Register, 64), err) && !allowed(s, cmd(Op::Unregister, 64), err));
    CHECK(!allowed(s, cmd(Op::Free, 64), err));
    CHECK(allowed(s, cmd(Op::Prep, 64), err) && allowed(s, cmd(Op::Combo, 64), err));
    s.held_mib = 64;   // prepared
    CHECK(!allowed(s, cmd(Op::Prep, 64), err) && !allowed(s, cmd(Op::Combo, 64), err));
    CHECK(!allowed(s, cmd(Op::Register, 128), err) && allowed(s, cmd(Op::Register, 64), err));
    CHECK(allowed(s, cmd(Op::Free, 64), err) && !allowed(s, cmd(Op::Unregister, 64), err));
    // one buffer at a time: no temporary buffer beside a held one, and no quit while one is held
    CHECK(!allowed(s, cmd(Op::AllocFree, 64), err) && err == "buffer_held");
    CHECK(!allowed(s, cmd(Op::AllocReadFree, 64), err) && err == "buffer_held");
    CHECK(!allowed(s, cmd(Op::Quit, 0), err) && err == "held");
    CHECK(allowed(s, cmd(Op::Noop, 64), err));
    s.registered = true;
    CHECK(!allowed(s, cmd(Op::Free, 64), err) && !allowed(s, cmd(Op::Register, 64), err));
    CHECK(!allowed(s, cmd(Op::Quit, 0), err) && err == "registered" && allowed(s, cmd(Op::Unregister, 64), err));
    CHECK(!allowed(s, cmd(Op::AllocReadFree, 64), err) && !allowed(s, cmd(Op::AllocFree, 64), err));
    s.registered = false;   // unregistered: register again (the H trials) or free
    CHECK(allowed(s, cmd(Op::Register, 64), err) && allowed(s, cmd(Op::Free, 64), err));
    s.held_mib = 0;
    s.faulted = true;
    for (Op op : {Op::Noop, Op::AllocFree, Op::AllocReadFree, Op::Prep, Op::Register, Op::Unregister, Op::Free,
                  Op::Combo, Op::Quit})
        CHECK(!allowed(s, cmd(op, 64), err) && err == "faulted");
    State empty;
    CHECK(allowed(empty, cmd(Op::Quit, 0), err));
    std::puts("state: at most one private buffer at a time, freed only unregistered, quit only with none held, "
              "nothing after a fault");
    CHECK(command_path("D:\\b", 7) == "D:\\b\\cmd_7.txt" && ack_path("D:\\b", 7) == "D:\\b\\ack_7.txt");
    std::puts("ok");
    return 0;
}
