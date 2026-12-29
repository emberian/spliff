#pragma once
// Narrow Darwin/arm64 C ABI of the trjitt interpreter. Unused
// storage in the simulator structs is opaque.
extern "C" {
struct TrjittSimSnapshot;
struct TrjittSimWorker;
struct TrjittSimClock {
    u64 slot;
    i64 start;
    u64 epoch, schedule;
    i64 time;
};
struct TrjittSimCompiledIx {
    u8 program_id_index;
    const u8 *accounts;
    u32 accounts_len;
    const u8 *data;
    u32 data_len;
};
struct TrjittSimTx {
    u8 num_required_signatures, num_readonly_signed, num_readonly_unsigned, static_accounts_len;
    const u8 (*static_accounts)[32];
    u8 recent_blockhash[32];
    const TrjittSimCompiledIx *instructions;
    u32 instructions_len, host_rules;
    u64 unused[2];
    const u8 (*signatures)[64];
    u32 signatures_len, limit;
    const u8 *message_bytes;
    u32 message_bytes_len, reserved;
};
struct TrjittSimOptions {
    u8 sig_verify, replace_recent_blockhash, check_blockhash, collect_logs, collect_inner_ixs;
    u8 reserved[19];
    const u8 (*requested_accounts)[32];
    u32 requested_accounts_len;
};
struct TrjittSimAccountUpdate {
    const u8 *key, *owner;
    u64 lamports;
    const u8 *data;
    u64 data_len, rent_epoch;
    u8 executable;
};
struct PostAccount {
    u8 exists, executable, pubkey[32], owner[32];
    u64 lamports, rent_epoch, data_len;
    const u8 *data;
};
struct Inner {
    u16 outer_ix_index, stack_height;
    u8 program_id[32], index, accounts_len, accounts[256];
    u16 data_len;
    u8 data[1024];
};
struct TrjittSimResult {
    struct {
        u32 kind, ix_index, custom_code;
    } err;
    u64 units_consumed, fee_lamports;
    u8 opaque[13452 - 32];
    u32 inner_ix_count, cap;
    Inner *inner_ixs;
    u8 records[1320 * 4];
    u32 post_account_count;
    PostAccount *post_accounts;
    u32 cow_lines_dirtied;
    u64 cow_bytes;
};
struct Instruction {
    u8 kind, subop, dst, src;
    i16 off;
    u16 reserved;
    u32 imm, hash;
    u64 imm64;
};
struct Program {
    const Instruction *insns;
    u64 reserved[2];
    u32 sbpf_ver;
    u64 reserved2, text_vaddr;
};
struct TrjittNativeCtx {
    u64 regs[11], unused;
    u32 exit_code;
    u64 skip[3], stack_len, heap, heap_len;
};
struct FrameAccount {
    u64 hdr_va, unused[3];
    u8 *hdr;
    u32 reserved;
    u8 is_dup;
};
struct TrjittSimFrameInfo {
    u32 depth, outer, n_accts;
    const u8 *program_id;
    const Program *program;
    u64 reserved[2];
    TrjittNativeCtx *ctx;
    FrameAccount *accts;
    u64 unused[3];
    u32 stack_dirty, heap_dirty;
};
struct TrjittSimExecHooks {
    void *user;
    int (*run)(void *, TrjittSimFrameInfo *);
    void (*builtin)(void *, const TrjittSimFrameInfo *, int, int);
};
struct TrjittSimdStats {
    u64 reserved[3], lane_insns_retired, unused, syscall_dispatches, tail;
};
enum {
    TRJITT_SIM_MODE_INTERPRET = 256,
    TRJITT_SIMD_BACKEND_PORTABLE = 1,
    TRJITT_SIM_ERR_OVERLAY_CAPACITY = 35,
    TRJITT_SIM_ERR_ENGINE = 37
};
enum {
    SIMD_OP_ENDIAN = 6,
    SIMD_OP_LDDW = 7,
    SIMD_OP_LDX = 8,
    SIMD_OP_CALL_IMM = 16,
    SIMD_OP_CALL_SYS = 17,
    SIMD_OP_CALL_REG = 18,
    SIMD_OP_EXIT = 19
};
enum {
    SIMD_ALU_ADD,
    SIMD_ALU_SUB,
    SIMD_ALU_MUL,
    SIMD_ALU_DIV,
    SIMD_ALU_OR,
    SIMD_ALU_AND,
    SIMD_ALU_LSH,
    SIMD_ALU_RSH,
    SIMD_ALU_NEG,
    SIMD_ALU_MOD,
    SIMD_ALU_XOR,
    SIMD_ALU_MOV,
    SIMD_ALU_ARSH,
    SIMD_ALU_SDIV,
    SIMD_ALU_SMOD,
    SIMD_ALU_UHMUL,
    SIMD_ALU_SHMUL,
    SIMD_ALU_HOR64
};
TrjittSimSnapshot *trjitt_sim_snapshot_new(u64, u64);
void trjitt_sim_snapshot_free(TrjittSimSnapshot *);
int trjitt_sim_snapshot_set_clock(TrjittSimSnapshot *, const TrjittSimClock *);
int trjitt_sim_snapshot_add_blockhash(TrjittSimSnapshot *, const u8 *);
int trjitt_sim_snapshot_add_account(TrjittSimSnapshot *, const u8 *, const u8 *, u64, const u8 *, u64, u8,
                                    u64);
int trjitt_sim_snapshot_add_program(TrjittSimSnapshot *, const u8 *, const u8 *, u64, u32);
const u8 *trjitt_sim_snapshot_program_sha256(const TrjittSimSnapshot *, const u8 *);
int trjitt_sim_snapshot_seal(TrjittSimSnapshot *);
TrjittSimWorker *trjitt_sim_worker_new(const TrjittSimSnapshot *);
void trjitt_sim_worker_free(TrjittSimWorker *);
void trjitt_sim_worker_set_exec_hooks(TrjittSimWorker *, const TrjittSimExecHooks *);
int trjitt_sim_transaction_with_state(TrjittSimWorker *, const TrjittSimTx *, const TrjittSimOptions *,
                                      const TrjittSimAccountUpdate *, size_t, TrjittSimResult *);
void trjitt_sim_result_clear(TrjittSimResult *);
i64 trjitt_simd_exec_batch(const Program *, TrjittNativeCtx *const *, size_t, u32, TrjittSimdStats *);
void trjitt_sim_base58_encode32(const u8 *, char *);
}
static_assert(sizeof(TrjittSimTx) == 112 && sizeof(TrjittSimOptions) == 40 &&
              sizeof(TrjittSimAccountUpdate) == 56);
static_assert(sizeof(Inner) == 1320 && sizeof(PostAccount) == 104 && sizeof(TrjittSimResult) == 18784);
static_assert(offsetof(TrjittSimFrameInfo, stack_dirty) == 88 && sizeof(FrameAccount) == 48);
static_assert(offsetof(TrjittNativeCtx, heap_len) == 144 && offsetof(Program, text_vaddr) == 40);
