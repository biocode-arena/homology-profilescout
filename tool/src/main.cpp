#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

static const int ALPHA_SIZE = 24;
static uint8_t CHAR_TO_AA[256];
static uint8_t ALPHA13[24];
static uint8_t ALPHA11[24];

static const int8_t BLOSUM62[ALPHA_SIZE][ALPHA_SIZE] = {
    { 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0,-2,-1, 0,-4},
    {-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3,-1, 0,-1,-4},
    {-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3, 3, 0,-1,-4},
    {-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3, 4, 1,-1,-4},
    { 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1,-3,-3,-2,-4},
    {-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2, 0, 3,-1,-4},
    {-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2, 1, 4,-1,-4},
    { 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3,-1,-2,-1,-4},
    {-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3, 0, 0,-1,-4},
    {-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3,-3,-3,-1,-4},
    {-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1,-4,-3,-1,-4},
    {-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2, 0, 1,-1,-4},
    {-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1,-3,-1,-1,-4},
    {-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1,-3,-3,-1,-4},
    {-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2,-2,-1,-2,-4},
    { 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2, 0, 0, 0,-4},
    { 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0,-1,-1, 0,-4},
    {-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3,-4,-3,-2,-4},
    {-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1,-3,-2,-1,-4},
    { 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4,-3,-2,-1,-4},
    {-2,-1, 3, 4,-3, 0, 1,-1, 0,-3,-4, 0,-3,-3,-2, 0,-1,-4,-3,-3, 4, 1,-1,-4},
    {-1, 0, 0, 1,-3, 3, 4,-2, 0,-3,-3, 1,-1,-3,-1, 0,-1,-3,-2,-2, 1, 4,-1,-4},
    { 0,-1,-1,-1,-2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-2, 0, 0,-2,-1,-1,-1,-1,-1,-4},
    {-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4, 1}
};

static const double BG_FREQ[20] = {
    0.07805, 0.05129, 0.04487, 0.05364, 0.01925,
    0.04264, 0.06295, 0.07377, 0.02199, 0.05142,
    0.09019, 0.05744, 0.02243, 0.03856, 0.05203,
    0.07120, 0.05841, 0.01330, 0.03216, 0.06441
};

static double EXP_BG[20];
static double COND_PROB[20][20];
static const double UNGAPPED_LAMBDA = 0.3176;

static void init_tables() {
    std::memset(CHAR_TO_AA, 22, sizeof(CHAR_TO_AA));
    const char* aa = "ARNDCQEGHILKMFPSTWYVBZX*";
    for (int i = 0; i < ALPHA_SIZE; ++i) {
        CHAR_TO_AA[(unsigned char)aa[i]] = (uint8_t)i;
        CHAR_TO_AA[(unsigned char)(aa[i] | 32)] = (uint8_t)i;
    }
    CHAR_TO_AA[(unsigned char)'U'] = 4;  CHAR_TO_AA[(unsigned char)'u'] = 4;
    CHAR_TO_AA[(unsigned char)'O'] = 11; CHAR_TO_AA[(unsigned char)'o'] = 11;
    CHAR_TO_AA[(unsigned char)'J'] = 10; CHAR_TO_AA[(unsigned char)'j'] = 10;

    for (int i = 0; i < 20; ++i) {
        double s = 0.0;
        for (int j = 0; j < 20; ++j) s += BG_FREQ[j] * BLOSUM62[i][j];
        EXP_BG[i] = s;
    }

    for (int b = 0; b < 20; ++b) {
        double Z = 0.0;
        for (int a = 0; a < 20; ++a) {
            COND_PROB[a][b] = BG_FREQ[a] * std::exp(UNGAPPED_LAMBDA * BLOSUM62[a][b]);
            Z += COND_PROB[a][b];
        }
        for (int a = 0; a < 20; ++a) COND_PROB[a][b] /= Z;
    }

    const uint8_t map13[20] = {
        0, 1, 2, 3, 4, 5, 3, 6, 7, 8, 8, 1, 8, 9, 10, 11, 11, 12, 9, 8
    };
    const uint8_t map11[20] = {
        0, 1, 2, 3, 4, 2, 3, 5, 6, 7, 7, 1, 7, 8, 9, 10, 10, 8, 8, 7
    };
    for (int i = 0; i < 20; ++i) {
        ALPHA13[i] = map13[i];
        ALPHA11[i] = map11[i];
    }
    for (int i = 20; i < 24; ++i) {
        ALPHA13[i] = 255;
        ALPHA11[i] = 255;
    }
}

struct SequenceSet {
    std::vector<char> id_data;
    std::vector<uint64_t> id_offsets;
    std::vector<uint8_t> data;
    std::vector<uint64_t> offsets;

    size_t size() const { return id_offsets.empty() ? 0 : id_offsets.size() - 1; }
    const char* id(size_t i) const { return id_data.data() + id_offsets[i]; }
    const uint8_t* seq(size_t i) const { return data.data() + offsets[i]; }
    uint32_t len(size_t i) const { return (uint32_t)(offsets[i + 1] - offsets[i]); }
};

static inline bool same_id(const char* a, const char* b) {
    return std::strcmp(a, b) == 0;
}

static void read_fasta(const char* path, SequenceSet& out) {
    FILE* fp = std::fopen(path, "rb");
    if (!fp) std::exit(1);
    char buf[65536];
    bool in_header = false;
    bool id_done = false;
    bool has_seq = false;
    while (size_t n = std::fread(buf, 1, sizeof(buf), fp)) {
        for (size_t i = 0; i < n; ++i) {
            char c = buf[i];
            if (in_header) {
                if (c == '\n') {
                    in_header = false;
                    out.id_data.push_back('\0');
                } else if (!id_done) {
                    if (c == ' ' || c == '\t' || c == '\r') id_done = true;
                    else out.id_data.push_back(c);
                }
            } else {
                if (c == '>') {
                    out.id_offsets.push_back(out.id_data.size());
                    out.offsets.push_back(out.data.size());
                    in_header = true;
                    id_done = false;
                    has_seq = true;
                } else if ((unsigned char)c > 32 && has_seq) {
                    out.data.push_back(CHAR_TO_AA[(unsigned char)c]);
                }
            }
        }
    }
    if (in_header) out.id_data.push_back('\0');
    out.id_offsets.push_back(out.id_data.size());
    out.offsets.push_back(out.data.size());
    std::fclose(fp);
}

static inline __m256i shift_left_1_u8(__m256i x) {
    __m256i perm = _mm256_permute2x128_si256(x, x, 0x08);
    return _mm256_alignr_epi8(x, perm, 15);
}

static inline __m256i shift_left_1_i16(__m256i x) {
    __m256i perm = _mm256_permute2x128_si256(x, x, 0x08);
    return _mm256_alignr_epi8(x, perm, 14);
}

static void compute_local_diff(const uint8_t* seq, uint32_t len, std::vector<double>& diff) {
    diff.assign(len, 0.0);
    const int W = 20;
    for (uint32_t i = 0; i < len; ++i) {
        uint8_t qi = seq[i];
        if (qi >= 20) continue;
        int start = std::max(0, (int)i - W);
        int end = std::min((int)len - 1, (int)i + W);
        double sum_win = 0.0;
        int cnt = 0;
        for (int k = start; k <= end; ++k) {
            if (k == (int)i) continue;
            uint8_t qk = seq[k];
            if (qk < 20) {
                sum_win += BLOSUM62[qi][qk];
                cnt++;
            }
        }
        if (cnt > 0) {
            diff[i] = (sum_win / cnt) - EXP_BG[qi];
        }
    }
}

static void compute_target_bt_vec(const uint8_t* seq, uint32_t len, double sym_target, double comp_scale, int scale_factor,
                                  std::vector<double>& diff_buf, int16_t* bt_out) {
    compute_local_diff(seq, len, diff_buf);
    double mean_diff = 0.0;
    for (double d : diff_buf) mean_diff += d;
    mean_diff /= std::max(1u, len);
    for (uint32_t j = 0; j < len; ++j) {
        double bc = -sym_target * comp_scale * (diff_buf[j] - mean_diff);
        bt_out[j] = (int16_t)std::lrint(scale_factor * bc);
    }
}

struct QueryProfile {
    uint32_t qlen, seg8, seg16;
    uint8_t bias8;
    std::vector<__m256i> prof8;
    std::vector<__m256i> prof16;
    std::vector<double> bias_corr;
    std::vector<int8_t> ungapped_sub;

    void build_single(const uint8_t* q, uint32_t len, double comp_scale, int scale_factor) {
        qlen = len;
        seg8 = (len + 31) / 32;
        seg16 = (len + 15) / 16;
        prof8.resize(ALPHA_SIZE * seg8);
        prof16.resize(ALPHA_SIZE * seg16);
        ungapped_sub.resize((size_t)len * ALPHA_SIZE);

        std::vector<double> diff;
        compute_local_diff(q, len, diff);
        double mean_diff = 0.0;
        for (double d : diff) mean_diff += d;
        mean_diff /= std::max(1u, len);

        bias_corr.assign(len, 0.0);
        if (comp_scale > 0.0) {
            for (uint32_t i = 0; i < len; ++i) {
                bias_corr[i] = -comp_scale * (diff[i] - mean_diff);
            }
        }

        for (uint32_t i = 0; i < len; ++i) {
            for (int a = 0; a < ALPHA_SIZE; ++a) {
                double val = (a < 20) ? (BLOSUM62[a][q[i]] + bias_corr[i]) : (double)BLOSUM62[a][q[i]];
                ungapped_sub[(size_t)i * ALPHA_SIZE + a] = (int8_t)std::clamp((int)std::lrint(2.0 * val), -16, 32);
            }
        }

        bias8 = 16;
        alignas(32) uint8_t tmp8[32];
        for (int a = 0; a < ALPHA_SIZE; ++a) {
            for (uint32_t s = 0; s < seg8; ++s) {
                for (uint32_t k = 0; k < 32; ++k) {
                    uint32_t pos = k * seg8 + s;
                    if (pos < len) {
                        double val = (a < 20) ? (BLOSUM62[a][q[pos]] + bias_corr[pos]) : (double)BLOSUM62[a][q[pos]];
                        int v = (int)std::lrint(2.0 * val) + (int)bias8;
                        tmp8[k] = (uint8_t)std::clamp(v, 0, 255);
                    } else {
                        tmp8[k] = (uint8_t)((int)bias8 - 8);
                    }
                }
                prof8[a * seg8 + s] = _mm256_load_si256((const __m256i*)tmp8);
            }
        }

        int pad_val = -4 * scale_factor;
        alignas(32) int16_t tmp16[16];
        for (int a = 0; a < ALPHA_SIZE; ++a) {
            for (uint32_t s = 0; s < seg16; ++s) {
                for (uint32_t k = 0; k < 16; ++k) {
                    uint32_t pos = k * seg16 + s;
                    if (pos < len) {
                        int v = (int)std::lrint(scale_factor * (BLOSUM62[a][q[pos]] + bias_corr[pos]));
                        if (a >= 20) v = (int)std::lrint(scale_factor * BLOSUM62[a][q[pos]]);
                        tmp16[k] = (int16_t)v;
                    } else {
                        tmp16[k] = (int16_t)pad_val;
                    }
                }
                prof16[a * seg16 + s] = _mm256_load_si256((const __m256i*)tmp16);
            }
        }
    }

    void build_from_pssm(const std::vector<double>& pssm_col_major, uint32_t len, int scale_factor) {
        qlen = len;
        seg8 = (len + 31) / 32;
        seg16 = (len + 15) / 16;
        prof8.resize(ALPHA_SIZE * seg8);
        prof16.resize(ALPHA_SIZE * seg16);
        ungapped_sub.resize((size_t)len * ALPHA_SIZE);

        for (uint32_t i = 0; i < len; ++i) {
            for (int a = 0; a < ALPHA_SIZE; ++a) {
                double val = (a < 20) ? (pssm_col_major[i * 20 + a] + bias_corr[i]) : -4.0;
                ungapped_sub[(size_t)i * ALPHA_SIZE + a] = (int8_t)std::clamp((int)std::lrint(2.0 * val), -24, 40);
            }
        }

        bias8 = 24;
        alignas(32) uint8_t tmp8[32];
        for (int a = 0; a < ALPHA_SIZE; ++a) {
            for (uint32_t s = 0; s < seg8; ++s) {
                for (uint32_t k = 0; k < 32; ++k) {
                    uint32_t pos = k * seg8 + s;
                    if (pos < len) {
                        double val = (a < 20) ? (pssm_col_major[pos * 20 + a] + bias_corr[pos]) : -4.0;
                        int v = (int)std::lrint(2.0 * val) + (int)bias8;
                        tmp8[k] = (uint8_t)std::clamp(v, 0, 255);
                    } else {
                        tmp8[k] = (uint8_t)((int)bias8 - 8);
                    }
                }
                prof8[a * seg8 + s] = _mm256_load_si256((const __m256i*)tmp8);
            }
        }

        int pad_val = -4 * scale_factor;
        alignas(32) int16_t tmp16[16];
        for (int a = 0; a < ALPHA_SIZE; ++a) {
            for (uint32_t s = 0; s < seg16; ++s) {
                for (uint32_t k = 0; k < 16; ++k) {
                    uint32_t pos = k * seg16 + s;
                    if (pos < len) {
                        double val = (a < 20) ? (pssm_col_major[pos * 20 + a] + bias_corr[pos]) : -4.0;
                        tmp16[k] = (int16_t)std::lrint(scale_factor * val);
                    } else {
                        tmp16[k] = (int16_t)pad_val;
                    }
                }
                prof16[a * seg16 + s] = _mm256_load_si256((const __m256i*)tmp16);
            }
        }
    }
};

struct SWWorkspace {
    std::vector<__m256i> vHStore, vHLoad, vE;
    std::vector<double> diff_buf;
    std::vector<int16_t> tmp_bt;
    std::vector<int32_t> cand_bt_ofs;
    std::vector<int16_t> cand_bt_pool;

    void ensure(size_t seg) {
        if (vHStore.size() < seg) { vHStore.resize(seg); vHLoad.resize(seg); vE.resize(seg); }
    }
};

static int sw_avx2_u8(const QueryProfile& qp, const uint8_t* t, uint32_t tlen,
                      SWWorkspace& ws) {
    const uint32_t seg = qp.seg8;
    ws.ensure(seg);
    __m256i *HStore = ws.vHStore.data(), *HLoad = ws.vHLoad.data(), *E = ws.vE.data();
    const __m256i vZero = _mm256_setzero_si256();
    const __m256i vBias = _mm256_set1_epi8((char)qp.bias8);
    const __m256i vGapOpen = _mm256_set1_epi8(22);
    const __m256i vGapExt = _mm256_set1_epi8(2);
    __m256i vMax = vZero;
    for (uint32_t s = 0; s < seg; ++s) HStore[s] = E[s] = vZero;

    for (uint32_t j = 0; j < tlen; ++j) {
        const __m256i* prof = qp.prof8.data() + (size_t)t[j] * seg;
        __m256i vF = vZero, vH = shift_left_1_u8(HStore[seg - 1]);
        std::swap(HLoad, HStore);
        for (uint32_t s = 0; s < seg; ++s) {
            vH = _mm256_subs_epu8(_mm256_adds_epu8(vH, prof[s]), vBias);
            __m256i vE_cur = E[s];
            vH = _mm256_max_epu8(vH, _mm256_max_epu8(vE_cur, vF));
            vMax = _mm256_max_epu8(vMax, vH);
            HStore[s] = vH;
            __m256i vH_open = _mm256_subs_epu8(vH, vGapOpen);
            E[s] = _mm256_max_epu8(_mm256_subs_epu8(vE_cur, vGapExt), vH_open);
            vF = _mm256_max_epu8(_mm256_subs_epu8(vF, vGapExt), vH_open);
            vH = HLoad[s];
        }
        vF = shift_left_1_u8(vF);
        uint32_t s = 0;
        while (!_mm256_testz_si256(_mm256_subs_epu8(vF, _mm256_subs_epu8(HStore[s], vGapOpen)),
                                   _mm256_set1_epi8(-1))) {
            HStore[s] = _mm256_max_epu8(HStore[s], vF);
            vMax = _mm256_max_epu8(vMax, HStore[s]);
            __m256i vH_open = _mm256_subs_epu8(HStore[s], vGapOpen);
            E[s] = _mm256_max_epu8(E[s], vH_open);
            vF = _mm256_subs_epu8(vF, vGapExt);
            if (++s >= seg) { vF = shift_left_1_u8(vF); s = 0; }
        }
    }
    alignas(32) uint8_t res[32];
    _mm256_store_si256((__m256i*)res, vMax);
    uint8_t best = 0;
    for (int k = 0; k < 32; ++k) if (res[k] > best) best = res[k];
    return (int)best;
}

static int sw_avx2_i16_sym(const QueryProfile& qp, const uint8_t* t, const int16_t* bt, uint32_t tlen,
                           int gap_open, int gap_ext, SWWorkspace& ws) {
    const uint32_t seg = qp.seg16;
    ws.ensure(seg);
    __m256i *HStore = ws.vHStore.data(), *HLoad = ws.vHLoad.data(), *E = ws.vE.data();
    const __m256i vZero = _mm256_setzero_si256();
    const __m256i vGapOpen = _mm256_set1_epi16((int16_t)gap_open);
    const __m256i vGapExt = _mm256_set1_epi16((int16_t)gap_ext);
    __m256i vMax = vZero;
    for (uint32_t s = 0; s < seg; ++s) HStore[s] = E[s] = vZero;
    for (uint32_t j = 0; j < tlen; ++j) {
        const __m256i* prof = qp.prof16.data() + (size_t)t[j] * seg;
        const __m256i vBt = _mm256_set1_epi16(bt[j]);
        __m256i vF = vZero, vH = shift_left_1_i16(HStore[seg - 1]);
        std::swap(HLoad, HStore);
        for (uint32_t s = 0; s < seg; ++s) {
            __m256i vSub = _mm256_adds_epi16(prof[s], vBt);
            vH = _mm256_max_epi16(_mm256_adds_epi16(vH, vSub), vZero);
            __m256i vE_cur = E[s];
            vH = _mm256_max_epi16(vH, _mm256_max_epi16(vE_cur, vF));
            vMax = _mm256_max_epi16(vMax, vH);
            HStore[s] = vH;
            __m256i vH_open = _mm256_subs_epu16(vH, vGapOpen);
            E[s] = _mm256_max_epi16(_mm256_subs_epu16(vE_cur, vGapExt), vH_open);
            vF = _mm256_max_epi16(_mm256_subs_epu16(vF, vGapExt), vH_open);
            vH = HLoad[s];
        }
        vF = shift_left_1_i16(vF);
        uint32_t s = 0;
        while (!_mm256_testz_si256(_mm256_cmpgt_epi16(vF, _mm256_subs_epu16(HStore[s], vGapOpen)),
                                   _mm256_set1_epi16(-1))) {
            HStore[s] = _mm256_max_epi16(HStore[s], vF);
            vMax = _mm256_max_epi16(vMax, HStore[s]);
            __m256i vH_open = _mm256_subs_epu16(HStore[s], vGapOpen);
            E[s] = _mm256_max_epi16(E[s], vH_open);
            vF = _mm256_subs_epu16(vF, vGapExt);
            if (++s >= seg) { vF = shift_left_1_i16(vF); s = 0; }
        }
    }
    alignas(32) int16_t res[16];
    _mm256_store_si256((__m256i*)res, vMax);
    int16_t best = 0;
    for (int k = 0; k < 16; ++k) if (res[k] > best) best = res[k];
    return (int)best;
}

static void sw_align_to_query(
    const uint8_t* q, uint32_t qlen, const double* q_bias,
    const uint8_t* t, uint32_t tlen, const int16_t* bt, int scale_factor,
    const std::vector<double>* pssm_scores,
    std::vector<uint8_t>& out_aligned_aa,
    std::vector<int32_t>& out_tpos_to_qpos,
    int& out_matches, int& out_identities)
{
    out_aligned_aa.assign(qlen, 255);
    out_tpos_to_qpos.assign(tlen, -1);
    out_matches = 0;
    out_identities = 0;

    const int gap_open = 11 * scale_factor;
    const int gap_ext = 1 * scale_factor;

    std::vector<int> H_prev(tlen + 1, 0), H_curr(tlen + 1, 0), E(tlen + 1, -1000000);
    std::vector<uint8_t> trace((size_t)(qlen + 1) * (tlen + 1), 0);

    int best_score = 0;
    uint32_t best_i = 0, best_j = 0;

    for (uint32_t i = 1; i <= qlen; ++i) {
        int F = -1000000;
        uint8_t qi = q[i - 1];
        int q_sub[ALPHA_SIZE];
        for (int a = 0; a < ALPHA_SIZE; ++a) {
            if (pssm_scores) {
                double v = (a < 20) ? ((*pssm_scores)[(i - 1) * 20 + a] + q_bias[i - 1]) : -4.0;
                q_sub[a] = (int)std::lrint(scale_factor * v);
            } else {
                double v = (a < 20) ? (BLOSUM62[a][qi] + q_bias[i - 1]) : (double)BLOSUM62[a][qi];
                q_sub[a] = (int)std::lrint(scale_factor * v);
            }
        }
        uint8_t* tr_row = trace.data() + (size_t)i * (tlen + 1);
        H_curr[0] = 0;
        for (uint32_t j = 1; j <= tlen; ++j) {
            uint8_t tj = t[j - 1];
            int sub = q_sub[tj] + (int)bt[j - 1];
            int h_diag = H_prev[j - 1] + sub;

            int e_ext = E[j] - gap_ext;
            int e_open = H_prev[j] - gap_open;
            uint8_t flags = 0;
            if (e_ext >= e_open) { E[j] = e_ext; flags |= 4; }
            else { E[j] = e_open; }

            int f_ext = F - gap_ext;
            int f_open = H_curr[j - 1] - gap_open;
            if (f_ext >= f_open) { F = f_ext; flags |= 8; }
            else { F = f_open; }

            int h = 0;
            uint8_t dir = 0;
            if (h_diag > h) { h = h_diag; dir = 1; }
            if (E[j] > h) { h = E[j]; dir = 2; }
            if (F > h) { h = F; dir = 3; }

            H_curr[j] = h;
            tr_row[j] = dir | flags;

            if (h > best_score) {
                best_score = h;
                best_i = i;
                best_j = j;
            }
        }
        std::swap(H_prev, H_curr);
    }

    uint32_t i = best_i, j = best_j;
    int state = 0;
    while (i > 0 && j > 0) {
        uint8_t tr = trace[(size_t)i * (tlen + 1) + j];
        if (state == 0) {
            uint8_t dir = tr & 3;
            if (dir == 0) break;
            if (dir == 1) {
                uint8_t tj = t[j - 1];
                if (tj < 20) {
                    out_aligned_aa[i - 1] = tj;
                    out_tpos_to_qpos[j - 1] = (int32_t)(i - 1);
                    out_matches++;
                    if (tj == q[i - 1]) out_identities++;
                }
                --i; --j;
            } else if (dir == 2) {
                state = 2;
            } else {
                state = 3;
            }
        } else if (state == 2) {
            bool ext = (tr & 4) != 0;
            --i;
            if (!ext) state = 0;
        } else {
            bool ext = (tr & 8) != 0;
            --j;
            if (!ext) state = 0;
        }
    }
}

struct Hit { uint32_t target_idx; float bitscore; double evalue; };

static inline bool is_exact_reverse(const uint8_t* a, uint32_t alen, const uint8_t* b, uint32_t blen) {
    if (alen != blen) return false;
    for (uint32_t i = 0; i < alen; ++i) {
        if (a[i] != b[alen - 1 - i]) return false;
    }
    return true;
}

static inline bool same_aa_composition(const uint8_t* a, uint32_t alen, const uint8_t* b, uint32_t blen) {
    if (alen != blen) return false;
    int cnt[ALPHA_SIZE] = {0};
    for (uint32_t i = 0; i < alen; ++i) {
        cnt[a[i]]++;
        cnt[b[i]]--;
    }
    for (int k = 0; k < 20; ++k) {
        if (cnt[k] != 0) return false;
    }
    return true;
}

static void build_pssm_from_msa(
    const uint8_t* q, uint32_t qlen,
    const std::vector<std::vector<uint8_t>>& msa_rows,
    const std::vector<double>& conf_weights,
    double beta_pseudo,
    std::vector<double>& out_pssm)
{
    const size_t n_seqs = msa_rows.size();
    out_pssm.assign(qlen * 20, 0.0);

    std::vector<double> seq_weights(n_seqs, 0.0);
    std::vector<int> aligned_cols(n_seqs, 0);
    for (uint32_t i = 0; i < qlen; ++i) {
        int counts[20] = {0};
        int r_types = 0;
        int n_al = 0;
        for (size_t k = 0; k < n_seqs; ++k) {
            uint8_t aa = msa_rows[k][i];
            if (aa < 20) {
                if (counts[aa] == 0) r_types++;
                counts[aa]++;
                n_al++;
            }
        }
        if (n_al >= 2 && r_types > 0) {
            for (size_t k = 0; k < n_seqs; ++k) {
                uint8_t aa = msa_rows[k][i];
                if (aa < 20) {
                    seq_weights[k] += 1.0 / (double)(r_types * counts[aa]);
                    aligned_cols[k]++;
                }
            }
        }
    }
    for (size_t k = 0; k < n_seqs; ++k) {
        if (aligned_cols[k] > 0) {
            seq_weights[k] = (seq_weights[k] / (double)aligned_cols[k]) * conf_weights[k];
        } else {
            seq_weights[k] = conf_weights[k];
        }
    }

    for (uint32_t i = 0; i < qlen; ++i) {
        uint8_t qi = q[i];
        if (qi >= 20) {
            for (int a = 0; a < 20; ++a) out_pssm[i * 20 + a] = -4.0;
            continue;
        }
        double f[20] = {0.0};
        double w_sum = 0.0;
        double eff_homolog_w = 0.0;
        int n_aligned = 0;
        for (size_t k = 0; k < n_seqs; ++k) {
            uint8_t aa = msa_rows[k][i];
            if (aa < 20) {
                f[aa] += seq_weights[k];
                w_sum += seq_weights[k];
                if (k > 0) eff_homolog_w += conf_weights[k];
                n_aligned++;
            }
        }
        if (w_sum <= 0.0 || n_aligned <= 1) {
            for (int a = 0; a < 20; ++a) out_pssm[i * 20 + a] = BLOSUM62[a][qi];
            continue;
        }
        for (int a = 0; a < 20; ++a) f[a] /= w_sum;

        double ent = 0.0;
        for (int a = 0; a < 20; ++a) {
            if (f[a] > 1e-9) ent -= f[a] * std::log(f[a]);
        }
        double neff_ent = std::exp(ent);
        double alpha = std::min(eff_homolog_w, neff_ent * 2.5);

        double g[20] = {0.0};
        for (int a = 0; a < 20; ++a) {
            double s = 0.0;
            for (int b = 0; b < 20; ++b) {
                s += f[b] * COND_PROB[a][b];
            }
            g[a] = s;
        }

        double col_scores[20];
        double exp_col = 0.0;
        double target_exp = 0.0;
        for (int b = 0; b < 20; ++b) target_exp += f[b] * EXP_BG[b];

        for (int a = 0; a < 20; ++a) {
            double q_prob = (alpha * f[a] + beta_pseudo * g[a]) / (alpha + beta_pseudo);
            col_scores[a] = std::log(std::max(q_prob, 1e-12) / BG_FREQ[a]) / UNGAPPED_LAMBDA;
            exp_col += BG_FREQ[a] * col_scores[a];
        }
        double shift = std::min(0.0, target_exp - exp_col);
        for (int a = 0; a < 20; ++a) {
            out_pssm[i * 20 + a] = col_scores[a] + shift;
        }
    }
}

// 6 weight-5 spaced seeds (4 in 13-letter alphabet, 2 in 11-letter alphabet)
static inline int32_t extract_seed13_1(const uint8_t* s, uint32_t pos, uint32_t len) {
    if (pos + 5 > len) return -1;
    uint32_t c0 = ALPHA13[s[pos]], c1 = ALPHA13[s[pos+1]], c2 = ALPHA13[s[pos+2]], c3 = ALPHA13[s[pos+3]], c4 = ALPHA13[s[pos+4]];
    if ((c0 | c1 | c2 | c3 | c4) >= 16) return -1;
    return (int32_t)(c0 + c1 * 13u + c2 * 169u + c3 * 2197u + c4 * 28561u);
}

static inline int32_t extract_seed13_2(const uint8_t* s, uint32_t pos, uint32_t len) {
    if (pos + 6 > len) return -1;
    uint32_t c0 = ALPHA13[s[pos]], c1 = ALPHA13[s[pos+1]], c2 = ALPHA13[s[pos+3]], c3 = ALPHA13[s[pos+4]], c4 = ALPHA13[s[pos+5]];
    if ((c0 | c1 | c2 | c3 | c4) >= 16) return -1;
    return (int32_t)(c0 + c1 * 13u + c2 * 169u + c3 * 2197u + c4 * 28561u);
}

static inline int32_t extract_seed13_3(const uint8_t* s, uint32_t pos, uint32_t len) {
    if (pos + 6 > len) return -1;
    uint32_t c0 = ALPHA13[s[pos]], c1 = ALPHA13[s[pos+1]], c2 = ALPHA13[s[pos+2]], c3 = ALPHA13[s[pos+4]], c4 = ALPHA13[s[pos+5]];
    if ((c0 | c1 | c2 | c3 | c4) >= 16) return -1;
    return (int32_t)(c0 + c1 * 13u + c2 * 169u + c3 * 2197u + c4 * 28561u);
}

static inline int32_t extract_seed13_4(const uint8_t* s, uint32_t pos, uint32_t len) {
    if (pos + 7 > len) return -1;
    uint32_t c0 = ALPHA13[s[pos]], c1 = ALPHA13[s[pos+1]], c2 = ALPHA13[s[pos+3]], c3 = ALPHA13[s[pos+5]], c4 = ALPHA13[s[pos+6]];
    if ((c0 | c1 | c2 | c3 | c4) >= 16) return -1;
    return (int32_t)(c0 + c1 * 13u + c2 * 169u + c3 * 2197u + c4 * 28561u);
}

static inline int32_t extract_seed11_5(const uint8_t* s, uint32_t pos, uint32_t len) {
    if (pos + 7 > len) return -1;
    uint32_t c0 = ALPHA11[s[pos]], c1 = ALPHA11[s[pos+1]], c2 = ALPHA11[s[pos+3]], c3 = ALPHA11[s[pos+5]], c4 = ALPHA11[s[pos+6]];
    if ((c0 | c1 | c2 | c3 | c4) >= 16) return -1;
    return (int32_t)(c0 + c1 * 11u + c2 * 121u + c3 * 1331u + c4 * 14641u);
}

static inline int32_t extract_seed11_6(const uint8_t* s, uint32_t pos, uint32_t len) {
    if (pos + 7 > len) return -1;
    uint32_t c0 = ALPHA11[s[pos]], c1 = ALPHA11[s[pos+1]], c2 = ALPHA11[s[pos+2]], c3 = ALPHA11[s[pos+5]], c4 = ALPHA11[s[pos+6]];
    if ((c0 | c1 | c2 | c3 | c4) >= 16) return -1;
    return (int32_t)(c0 + c1 * 11u + c2 * 121u + c3 * 1331u + c4 * 14641u);
}

struct CSRSeedTable {
    uint32_t n_buckets;
    std::vector<uint32_t> head;
    std::vector<uint32_t> post;

    void build(uint32_t nb, std::vector<std::pair<uint32_t, uint32_t>>& entries) {
        n_buckets = nb;
        std::sort(entries.begin(), entries.end());
        entries.erase(std::unique(entries.begin(), entries.end()), entries.end());

        head.assign(nb + 1, 0);
        for (const auto& e : entries) head[e.first + 1]++;
        for (uint32_t i = 0; i < nb; ++i) head[i + 1] += head[i];
        post.resize(entries.size());
        for (size_t i = 0; i < entries.size(); ++i) post[i] = entries[i].second;
    }
};

static inline int extend_ungapped_xdrop(
    const int8_t* q_sub, uint32_t qlen,
    const uint8_t* tseq, uint32_t tlen,
    uint32_t q_pos, uint32_t j,
    uint32_t& out_end_j)
{
    const int X_DROP = 24;
    int cur = 0;
    int max_fwd = 0;
    uint32_t qi = q_pos, tj = j;
    uint32_t best_tj = j;
    while (qi < qlen && tj < tlen) {
        cur += (int)q_sub[(size_t)qi * ALPHA_SIZE + tseq[tj]];
        if (cur >= max_fwd) {
            max_fwd = cur;
            best_tj = tj;
        } else if (max_fwd - cur > X_DROP) {
            break;
        }
        ++qi; ++tj;
    }
    out_end_j = best_tj;
    if (max_fwd < 14) return max_fwd;

    int max_tot = max_fwd;
    cur = max_fwd;
    if (q_pos > 0 && j > 0) {
        uint32_t bqi = q_pos - 1, btj = j - 1;
        while (true) {
            cur += (int)q_sub[(size_t)bqi * ALPHA_SIZE + tseq[btj]];
            if (cur > max_tot) {
                max_tot = cur;
            } else if (max_tot - cur > X_DROP) {
                break;
            }
            if (bqi == 0 || btj == 0) break;
            --bqi; --btj;
        }
    }
    return max_tot;
}

static inline const int16_t* get_cand_bt(
    size_t ci, uint32_t t, const SequenceSet& db, const std::vector<int16_t>& global_db_bt,
    double sym_target, double comp_scale, int scale_factor, SWWorkspace& ws)
{
    if (!global_db_bt.empty()) {
        return global_db_bt.data() + db.offsets[t];
    }
    int32_t ofs = ws.cand_bt_ofs[ci];
    if (ofs >= 0) {
        return ws.cand_bt_pool.data() + ofs;
    }
    uint32_t len = db.len(t);
    int32_t new_ofs = (int32_t)ws.cand_bt_pool.size();
    ws.cand_bt_ofs[ci] = new_ofs;
    ws.cand_bt_pool.resize((size_t)new_ofs + len);
    compute_target_bt_vec(db.seq(t), len, sym_target, comp_scale, scale_factor,
                          ws.diff_buf, ws.cand_bt_pool.data() + new_ofs);
    return ws.cand_bt_pool.data() + new_ofs;
}

static inline double score_target_2level_lazy(
    size_t ci, uint32_t t, const QueryProfile& qp, const SequenceSet& db,
    const std::vector<int16_t>& global_db_bt,
    double sym_target, double comp_scale, int scale_factor,
    double len_pen, double min_u8_bs,
    double LAMBDA_16, int GAP_OPEN_16, int GAP_EXT_16,
    SWWorkspace& ws)
{
    const double LAMBDA_U8 = 0.267 / 2.0;
    const double LN2 = 0.6931471805599453;
    const double LN_K = std::log(0.041);
    const uint8_t* tseq = db.seq(t);
    const uint32_t tlen = db.len(t);
    int raw8 = sw_avx2_u8(qp, tseq, tlen, ws);
    if (raw8 < 255 - (int)qp.bias8) {
        double bs8 = ((LAMBDA_U8 * (double)raw8) - LN_K) / LN2 - len_pen;
        if (bs8 < min_u8_bs) {
            return bs8 - 2.0;
        }
    }
    const int16_t* bt_ptr = get_cand_bt(ci, t, db, global_db_bt, sym_target, comp_scale, scale_factor, ws);
    int raw16 = sw_avx2_i16_sym(qp, tseq, bt_ptr, tlen, GAP_OPEN_16, GAP_EXT_16, ws);
    return ((LAMBDA_16 * (double)raw16) - LN_K) / LN2 - len_pen;
}

static void run_query_stage3(
    size_t q, const std::vector<uint32_t>& cand_tids,
    const SequenceSet& queries, const SequenceSet& db,
    const std::vector<int16_t>& global_db_bt,
    const std::vector<float>& db_len_pen,
    double avg_db_len, double sym_target, double comp_scale, int scale_factor,
    double beta_pseudo, double bs_thresh, double fps_weight, double cap_slope,
    int n_iters, int max_fps_homologs,
    SWWorkspace& ws, std::vector<Hit>& out_hits)
{
    const size_t n_cand = cand_tids.size();
    if (n_cand == 0) return;

    const size_t n_db = db.size();
    const double LAMBDA = 0.267 / scale_factor;
    const double LN2 = 0.6931471805599453;
    const int GAP_OPEN = 11 * scale_factor;
    const int GAP_EXT = 1 * scale_factor;

    if (global_db_bt.empty()) {
        ws.cand_bt_ofs.assign(n_cand, -1);
        ws.cand_bt_pool.clear();
    }

    const uint8_t* qseq = queries.seq(q);
    const uint32_t qlen = queries.len(q);
    const char* qid = queries.id(q);
    const double q_len_pen = std::log((double)qlen / 150.0) / LN2;
    QueryProfile qp;
    qp.build_single(qseq, qlen, comp_scale, scale_factor);

    std::vector<float> pass1_bs(n_cand);
    std::vector<uint32_t> cands(n_cand);
    for (size_t ci = 0; ci < n_cand; ++ci) {
        uint32_t t = cand_tids[ci];
        cands[ci] = (uint32_t)ci;
        if (!same_id(db.id(t), qid) && is_exact_reverse(qseq, qlen, db.seq(t), db.len(t))) {
            pass1_bs[ci] = -100.0f;
            continue;
        }
        double len_pen = q_len_pen + db_len_pen[t];
        double bitscore = score_target_2level_lazy(
            ci, t, qp, db, global_db_bt, sym_target, comp_scale, scale_factor,
            len_pen, 21.5, LAMBDA, GAP_OPEN, GAP_EXT, ws);
        pass1_bs[ci] = (float)bitscore;
    }

    std::vector<float> cur_bs = pass1_bs;
    std::vector<float> first_msa_bs(n_cand, -1e9f);
    std::vector<uint8_t> ever_in_msa(n_cand, 0);
    std::vector<double> cur_pssm;
    std::vector<uint32_t> rep_homologs;
    std::vector<double> rep_weights;
    std::vector<uint32_t> msa_tids;
    std::vector<uint32_t> active_cands;

    for (int iter = 1; iter < n_iters; ++iter) {
        std::partial_sort(cands.begin(), cands.begin() + std::min((size_t)180, cands.size()), cands.end(),
            [&](uint32_t a, uint32_t b) { return cur_bs[a] != cur_bs[b] ? cur_bs[a] > cur_bs[b] : a < b; });

        std::vector<std::vector<uint8_t>> msa_rows;
        std::vector<double> conf_weights;
        msa_rows.emplace_back(qseq, qseq + qlen);
        conf_weights.push_back(1.0);
        msa_tids.clear();

        if (iter == n_iters - 1) {
            rep_homologs.clear();
            rep_weights.clear();
        }

        bool has_strong_iter1 = false;
        for (size_t idx = 0; idx < std::min((size_t)10, cands.size()); ++idx) {
            uint32_t ci = cands[idx];
            uint32_t tid = cand_tids[ci];
            if (same_id(db.id(tid), qid)) continue;
            if (cur_bs[ci] >= 36.0f) { has_strong_iter1 = true; break; }
        }
        double iter_thresh = (iter == 1 && has_strong_iter1) ? std::max(bs_thresh, 35.8) : bs_thresh;

        for (size_t idx = 0; idx < std::min((size_t)180, cands.size()); ++idx) {
            uint32_t ci = cands[idx];
            uint32_t tid = cand_tids[ci];
            float bs = cur_bs[ci];
            if (bs < iter_thresh) break;
            if (same_id(db.id(tid), qid)) continue;

            bool rev_of_homolog = false;
            for (uint32_t htid : msa_tids) {
                if (is_exact_reverse(db.seq(htid), db.len(htid), db.seq(tid), db.len(tid))) {
                    rev_of_homolog = true;
                    break;
                }
            }
            if (rev_of_homolog) {
                cur_bs[ci] = -100.0f;
                continue;
            }

            const int16_t* bt_ptr = get_cand_bt(ci, tid, db, global_db_bt, sym_target, comp_scale, scale_factor, ws);
            std::vector<uint8_t> aligned_aa;
            std::vector<int32_t> dummy_map;
            int matches = 0, identities = 0;
            sw_align_to_query(qseq, qlen, qp.bias_corr.data(),
                              db.seq(tid), db.len(tid), bt_ptr, scale_factor,
                              cur_pssm.empty() ? nullptr : &cur_pssm,
                              aligned_aa, dummy_map, matches, identities);
            if (matches < 25) continue;
            double id_frac = (double)identities / (double)matches;
            if (id_frac > 0.96) continue;

            bool redundant = false;
            bool rep_redundant = (id_frac > 0.85);
            for (size_t r = 1; r < msa_rows.size(); ++r) {
                int same = 0, both = 0;
                for (uint32_t i = 0; i < qlen; ++i) {
                    if (aligned_aa[i] < 20 && msa_rows[r][i] < 20) {
                        both++;
                        if (aligned_aa[i] == msa_rows[r][i]) same++;
                    }
                }
                if (both >= 20) {
                    double frac = (double)same / both;
                    if (frac > 0.92) { redundant = true; break; }
                    if (frac > 0.80) rep_redundant = true;
                }
            }
            if (redundant) continue;

            if (!ever_in_msa[ci]) {
                first_msa_bs[ci] = bs;
                ever_in_msa[ci] = 1;
            }
            double cw = std::clamp(((double)bs - (bs_thresh - 1.5)) / 10.0, 0.15, 1.0);
            msa_rows.push_back(std::move(aligned_aa));
            conf_weights.push_back(cw);
            msa_tids.push_back(tid);

            if (iter == n_iters - 1 && !rep_redundant && bs >= 36.0f && (int)rep_homologs.size() < max_fps_homologs) {
                rep_homologs.push_back(tid);
                rep_weights.push_back(std::clamp(((double)bs - 34.0) / 14.0, 0.2, 1.0));
            }
            if (msa_rows.size() >= 60) break;
        }

        if (msa_rows.size() <= 1) break;

        build_pssm_from_msa(qseq, qlen, msa_rows, conf_weights, beta_pseudo, cur_pssm);
        qp.build_from_pssm(cur_pssm, qlen, scale_factor);

        double u8_cut = (iter == n_iters - 1) ? 21.5 : 24.0;
        for (size_t ci = 0; ci < n_cand; ++ci) {
            if (cur_bs[ci] < -50.0f) continue;
            uint32_t t = cand_tids[ci];
            double len_pen = q_len_pen + db_len_pen[t];
            double pssm_bs = score_target_2level_lazy(
                ci, t, qp, db, global_db_bt, sym_target, comp_scale, scale_factor,
                len_pen, u8_cut, LAMBDA, GAP_OPEN, GAP_EXT, ws);
            cur_bs[ci] = (float)(0.15 * cur_bs[ci] + 0.85 * pssm_bs);
        }
    }

    for (uint32_t htid : msa_tids) {
        const uint8_t* hseq = db.seq(htid);
        uint32_t hlen = db.len(htid);
        for (size_t ci = 0; ci < n_cand; ++ci) {
            uint32_t t = cand_tids[ci];
            if (t == htid || db.len(t) != hlen) continue;
            if (is_exact_reverse(hseq, hlen, db.seq(t), hlen)) {
                cur_bs[ci] = -100.0f;
            }
        }
    }

    std::vector<float> fps_bonus_vec(n_cand, 0.0f);
    if (fps_weight > 0.0 && !rep_homologs.empty()) {
        size_t fps_pool_sz = std::min((size_t)1200, n_cand);
        std::partial_sort(cands.begin(), cands.begin() + fps_pool_sz, cands.end(),
            [&](uint32_t a, uint32_t b) { return cur_bs[a] != cur_bs[b] ? cur_bs[a] > cur_bs[b] : a < b; });

        std::vector<QueryProfile> h_profs(rep_homologs.size());
        std::vector<double> h_len_pens(rep_homologs.size());
        for (size_t m = 0; m < rep_homologs.size(); ++m) {
            uint32_t hid = rep_homologs[m];
            h_profs[m].build_single(db.seq(hid), db.len(hid), comp_scale, scale_factor);
            h_len_pens[m] = std::log((double)db.len(hid) / 150.0) / LN2;
        }

        for (size_t idx = 0; idx < fps_pool_sz; ++idx) {
            uint32_t ci = cands[idx];
            if (cur_bs[ci] < 19.5f) break;
            uint32_t t = cand_tids[ci];

            double max1 = 0.0, max2 = 0.0, sum_excess = 0.0;
            for (size_t m = 0; m < rep_homologs.size(); ++m) {
                uint32_t hid = rep_homologs[m];
                if (hid == t) continue;
                if (same_aa_composition(db.seq(hid), db.len(hid), db.seq(t), db.len(t))) continue;
                double len_pen = h_len_pens[m] + db_len_pen[t];
                double hbs = score_target_2level_lazy(
                    ci, t, h_profs[m], db, global_db_bt, sym_target, comp_scale, scale_factor,
                    len_pen, 24.5, LAMBDA, GAP_OPEN, GAP_EXT, ws);
                double excess = rep_weights[m] * std::max(0.0, hbs - 26.5);
                sum_excess += excess;
                if (excess > max1) { max2 = max1; max1 = excess; }
                else if (excess > max2) { max2 = excess; }
            }
            double mean_excess = sum_excess / (double)rep_homologs.size();
            double bonus = fps_weight * (0.4 * max1 + 0.4 * max2 + 0.5 * mean_excess);
            fps_bonus_vec[ci] = (float)bonus;
            cur_bs[ci] += (float)bonus;
        }
    }

    std::vector<float> rank_bs = cur_bs;
    std::vector<float> report_bs = cur_bs;
    if (cap_slope > 0.0) {
        for (size_t ci = 0; ci < n_cand; ++ci) {
            if (ever_in_msa[ci]) {
                float rank_indep = first_msa_bs[ci] + 2.0f * fps_bonus_vec[ci];
                if (rank_indep < 38.0f && cur_bs[ci] < 90.0f) {
                    float max_rank = rank_indep + (float)cap_slope * std::max(0.0f, rank_indep - 33.0f);
                    if (rank_bs[ci] > max_rank) {
                        rank_bs[ci] = max_rank + 0.25f * (rank_bs[ci] - max_rank);
                    }
                }
                if (first_msa_bs[ci] < 38.0f) {
                    float max_rep = first_msa_bs[ci] + (float)cap_slope * std::max(0.0f, first_msa_bs[ci] - 33.0f);
                    if (report_bs[ci] > max_rep) {
                        report_bs[ci] = max_rep + 0.05f * (report_bs[ci] - max_rep);
                    }
                }
            }
        }
    }

    struct CandHit { uint32_t target_idx; float r_bs; float rep_bs; };
    std::vector<CandHit> chits;
    chits.reserve(std::min((size_t)4096, n_cand));
    for (size_t ci = 0; ci < n_cand; ++ci) {
        double evalue_check = (double)n_db * 150.0 * avg_db_len * std::pow(2.0, -(double)report_bs[ci]);
        if (evalue_check <= 10.0) {
            chits.push_back(CandHit{cand_tids[ci], rank_bs[ci], report_bs[ci]});
        }
    }
    std::sort(chits.begin(), chits.end(), [](const CandHit& a, const CandHit& b) {
        if (a.r_bs != b.r_bs) return a.r_bs > b.r_bs;
        return a.target_idx < b.target_idx;
    });
    if (chits.size() > 4000) chits.resize(4000);

    for (int i = (int)chits.size() - 2; i >= 0; --i) {
        if (chits[i].rep_bs < chits[i + 1].rep_bs) {
            chits[i].rep_bs = chits[i + 1].rep_bs;
        }
    }

    out_hits.clear();
    out_hits.reserve(chits.size());
    for (const CandHit& ch : chits) {
        float b = ch.rep_bs;
        double evalue = (double)n_db * 150.0 * avg_db_len * std::pow(2.0, -(double)b);
        if (evalue <= 10.0) {
            out_hits.push_back(Hit{ch.target_idx, b, evalue});
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 4) return 1;
    const char* queries_path = argv[1];
    const char* db_path = argv[2];
    const char* out_path = argv[3];
    int num_threads = (argc > 4) ? std::max(1, std::atoi(argv[4])) : 8;
    bool force_prefilter = (argc > 5) ? (std::atoi(argv[5]) != 0) : false;

    const double bs_thresh = 34.0;
    const double fps_weight = 0.35;
    const double cap_slope = 1.5;
    const int n_iters = 4;
    const int max_fps_homologs = 10;
    const double beta_pseudo = 11.0;
    const int scale_factor = 8;
    const double comp_scale = 0.3;
    const double sym_target = 0.5;

    omp_set_num_threads(num_threads);
    init_tables();

    SequenceSet queries, db;
    read_fasta(queries_path, queries);
    read_fasta(db_path, db);
    const size_t n_queries = queries.size(), n_db = db.size();
    if (n_queries == 0 || n_db == 0) {
        FILE* out_fp = std::fopen(out_path, "wb");
        if (out_fp) std::fclose(out_fp);
        return 0;
    }

    const double total_db_letters = (double)db.data.size();
    const double avg_db_len = total_db_letters / (double)n_db;
    const double LAMBDA = 0.267 / scale_factor;
    const double LN2 = 0.6931471805599453;
    const int GAP_OPEN = 11 * scale_factor;
    const int GAP_EXT = 1 * scale_factor;

    // Precompute target length penalties; precompute global_db_bt only for databases <= 1.5M sequences
    const bool precompute_bt = (!force_prefilter && n_db <= 1500000);
    std::vector<int16_t> global_db_bt;
    if (precompute_bt) {
        global_db_bt.resize(db.data.size(), 0);
    }
    std::vector<float> db_len_pen(n_db, 0.0f);
    #pragma omp parallel
    {
        std::vector<double> diff_buf;
        #pragma omp for schedule(dynamic, 256)
        for (size_t t = 0; t < n_db; ++t) {
            uint32_t len = db.len(t);
            db_len_pen[t] = (float)(std::log((double)std::max(1u, len) / avg_db_len) / LN2);
            if (precompute_bt) {
                compute_target_bt_vec(db.seq(t), len, sym_target, comp_scale, scale_factor,
                                      diff_buf, global_db_bt.data() + db.offsets[t]);
            }
        }
    }

    std::vector<std::vector<Hit>> all_hits(n_queries);
    const bool use_prefilter = force_prefilter || (n_db > 35000);

    if (!use_prefilter) {
        std::vector<uint32_t> all_tids(n_db);
        for (size_t t = 0; t < n_db; ++t) all_tids[t] = (uint32_t)t;

        #pragma omp parallel
        {
            SWWorkspace ws;
            #pragma omp for schedule(dynamic, 1)
            for (size_t q = 0; q < n_queries; ++q) {
                run_query_stage3(q, all_tids, queries, db, global_db_bt, db_len_pen,
                                 avg_db_len, sym_target, comp_scale, scale_factor,
                                 beta_pseudo, bs_thresh, fps_weight, cap_slope,
                                 n_iters, max_fps_homologs, ws, all_hits[q]);
            }
        }
    } else {
        const size_t Q_BATCH = 1600;
        const size_t max_stage1_ungapped = 8500;
        const size_t max_stage2_ungapped = 8500;
        const size_t keep_thread = 2000;
        const size_t cap_thread = keep_thread * 2;

        for (size_t q_start = 0; q_start < n_queries; q_start += Q_BATCH) {
            const size_t q_end = std::min(n_queries, q_start + Q_BATCH);
            const size_t B = q_end - q_start;

            std::vector<QueryProfile> q_profs(B);
            #pragma omp parallel for schedule(dynamic, 1)
            for (size_t qloc = 0; qloc < B; ++qloc) {
                size_t q = q_start + qloc;
                q_profs[qloc].build_single(queries.seq(q), queries.len(q), comp_scale, scale_factor);
            }

            std::vector<std::pair<uint32_t, uint32_t>> entries1, entries2, entries3, entries4, entries5, entries6;
            for (size_t qloc = 0; qloc < B; ++qloc) {
                size_t q = q_start + qloc;
                const uint8_t* qseq = queries.seq(q);
                uint32_t qlen = std::min(queries.len(q), 65535u);
                uint32_t qtag = (uint32_t)(qloc << 16);
                for (uint32_t i = 0; i < qlen; ++i) {
                    int32_t c1 = extract_seed13_1(qseq, i, qlen);
                    if (c1 >= 0) entries1.emplace_back((uint32_t)c1, qtag | i);
                    int32_t c2 = extract_seed13_2(qseq, i, qlen);
                    if (c2 >= 0) entries2.emplace_back((uint32_t)c2, qtag | i);
                    int32_t c3 = extract_seed13_3(qseq, i, qlen);
                    if (c3 >= 0) entries3.emplace_back((uint32_t)c3, qtag | i);
                    int32_t c4 = extract_seed13_4(qseq, i, qlen);
                    if (c4 >= 0) entries4.emplace_back((uint32_t)c4, qtag | i);
                    int32_t c5 = extract_seed11_5(qseq, i, qlen);
                    if (c5 >= 0) entries5.emplace_back((uint32_t)c5, qtag | i);
                    int32_t c6 = extract_seed11_6(qseq, i, qlen);
                    if (c6 >= 0) entries6.emplace_back((uint32_t)c6, qtag | i);
                }
            }
            CSRSeedTable tab1, tab2, tab3, tab4, tab5, tab6;
            tab1.build(371293u, entries1);
            tab2.build(371293u, entries2);
            tab3.build(371293u, entries3);
            tab4.build(371293u, entries4);
            tab5.build(161051u, entries5);
            tab6.build(161051u, entries6);

            std::vector<std::vector<std::pair<uint16_t, uint32_t>>> stage1_cands(B);
            std::vector<std::vector<std::vector<std::pair<uint16_t, uint32_t>>>> tl_cands(
                num_threads, std::vector<std::vector<std::pair<uint16_t, uint32_t>>>(B));

            #pragma omp parallel
            {
                int tid_omp = omp_get_thread_num();
                auto& my_cands = tl_cands[tid_omp];
                std::vector<uint16_t> min_adj(B, 24);
                std::vector<int16_t> last_diag(B, -32768);
                std::vector<uint16_t> last_end_j(B, 0);
                std::vector<uint16_t> best1(B, 0);
                std::vector<uint16_t> best2(B, 0);
                std::vector<int16_t> best1_diag(B, -32768);
                std::vector<uint16_t> touched;
                touched.reserve(B);

                auto process_posting = [&](uint32_t p, uint32_t j, const uint8_t* tseq, uint32_t tlen) {
                    uint32_t qloc = p >> 16;
                    uint32_t qpos = p & 0xFFFFu;
                    int16_t d = (int16_t)((int)j - (int)qpos);
                    if (last_diag[qloc] == d && j <= last_end_j[qloc]) return;
                    if (last_diag[qloc] == -32768 && best1[qloc] == 0) touched.push_back((uint16_t)qloc);

                    const int8_t* q_sub = q_profs[qloc].ungapped_sub.data();
                    uint32_t qlen = q_profs[qloc].qlen;
                    uint32_t end_j = j;
                    int sc = extend_ungapped_xdrop(q_sub, qlen, tseq, tlen, qpos, j, end_j);
                    last_diag[qloc] = d;
                    last_end_j[qloc] = (uint16_t)std::min(end_j, 65535u);

                    if (sc > (int)best1[qloc]) {
                        if (best1[qloc] > 0 && std::abs((int)d - (int)best1_diag[qloc]) >= 3 && std::abs((int)d - (int)best1_diag[qloc]) <= 32) {
                            if (best1[qloc] > best2[qloc]) best2[qloc] = best1[qloc];
                        }
                        best1[qloc] = (uint16_t)sc;
                        best1_diag[qloc] = d;
                    } else if (sc > (int)best2[qloc] && std::abs((int)d - (int)best1_diag[qloc]) >= 3 && std::abs((int)d - (int)best1_diag[qloc]) <= 32) {
                        best2[qloc] = (uint16_t)sc;
                    }
                };

                #pragma omp for schedule(dynamic, 128)
                for (size_t t = 0; t < n_db; ++t) {
                    const uint8_t* tseq = db.seq(t);
                    uint32_t tlen = db.len(t);
                    int lpen_ungapped = (int)std::lrint(4.365f * db_len_pen[t]);
                    for (uint32_t j = 0; j < tlen; ++j) {
                        int32_t c1 = extract_seed13_1(tseq, j, tlen);
                        if (c1 >= 0) {
                            uint32_t b = tab1.head[c1], e = tab1.head[c1 + 1];
                            for (uint32_t k = b; k < e; ++k) process_posting(tab1.post[k], j, tseq, tlen);
                        }
                        int32_t c2 = extract_seed13_2(tseq, j, tlen);
                        if (c2 >= 0) {
                            uint32_t b = tab2.head[c2], e = tab2.head[c2 + 1];
                            for (uint32_t k = b; k < e; ++k) process_posting(tab2.post[k], j, tseq, tlen);
                        }
                        int32_t c3 = extract_seed13_3(tseq, j, tlen);
                        if (c3 >= 0) {
                            uint32_t b = tab3.head[c3], e = tab3.head[c3 + 1];
                            for (uint32_t k = b; k < e; ++k) process_posting(tab3.post[k], j, tseq, tlen);
                        }
                        int32_t c4 = extract_seed13_4(tseq, j, tlen);
                        if (c4 >= 0) {
                            uint32_t b = tab4.head[c4], e = tab4.head[c4 + 1];
                            for (uint32_t k = b; k < e; ++k) process_posting(tab4.post[k], j, tseq, tlen);
                        }
                        int32_t c5 = extract_seed11_5(tseq, j, tlen);
                        if (c5 >= 0) {
                            uint32_t b = tab5.head[c5], e = tab5.head[c5 + 1];
                            for (uint32_t k = b; k < e; ++k) process_posting(tab5.post[k], j, tseq, tlen);
                        }
                        int32_t c6 = extract_seed11_6(tseq, j, tlen);
                        if (c6 >= 0) {
                            uint32_t b = tab6.head[c6], e = tab6.head[c6 + 1];
                            for (uint32_t k = b; k < e; ++k) process_posting(tab6.post[k], j, tseq, tlen);
                        }
                    }
                    for (uint16_t qloc : touched) {
                        if (best1[qloc] > 0) {
                            int raw_comb = (int)best1[qloc] + (best2[qloc] > 18 ? (int)((best2[qloc] - 18) / 2) : 0);
                            int adj_comb = raw_comb - lpen_ungapped;
                            if (adj_comb >= (int)min_adj[qloc]) {
                                auto& vec = my_cands[qloc];
                                vec.emplace_back((uint16_t)adj_comb, (uint32_t)t);
                                if (vec.size() >= cap_thread) {
                                    std::nth_element(vec.begin(), vec.begin() + keep_thread, vec.end(),
                                        [](const auto& a, const auto& b) { return a.first > b.first; });
                                    min_adj[qloc] = vec[keep_thread - 1].first;
                                    vec.resize(keep_thread);
                                }
                            }
                        }
                        last_diag[qloc] = -32768;
                        last_end_j[qloc] = 0;
                        best1[qloc] = 0;
                        best2[qloc] = 0;
                        best1_diag[qloc] = -32768;
                    }
                    touched.clear();
                }
            }

            std::vector<std::vector<double>> iter1_pssm(B);
            std::vector<std::vector<std::pair<uint32_t, uint32_t>>> q_s2_e1(B), q_s2_e2(B), q_s2_e3(B), q_s2_e4(B), q_s2_e5(B), q_s2_e6(B);

            #pragma omp parallel
            {
                SWWorkspace ws;
                #pragma omp for schedule(dynamic, 1)
                for (size_t qloc = 0; qloc < B; ++qloc) {
                    size_t q = q_start + qloc;
                    auto& cvec = stage1_cands[qloc];
                    size_t tot = 0;
                    for (int th = 0; th < num_threads; ++th) tot += tl_cands[th][qloc].size();
                    cvec.reserve(tot);
                    for (int th = 0; th < num_threads; ++th) {
                        cvec.insert(cvec.end(), tl_cands[th][qloc].begin(), tl_cands[th][qloc].end());
                        std::vector<std::pair<uint16_t, uint32_t>>().swap(tl_cands[th][qloc]);
                    }
                    if (cvec.size() > max_stage1_ungapped) {
                        std::partial_sort(cvec.begin(), cvec.begin() + max_stage1_ungapped, cvec.end(),
                            [](const auto& a, const auto& b) { return a.first > b.first; });
                        cvec.resize(max_stage1_ungapped);
                    } else {
                        std::sort(cvec.begin(), cvec.end(),
                            [](const auto& a, const auto& b) { return a.first > b.first; });
                    }
                    const size_t n_s1 = cvec.size();
                    for (size_t i = 0; i < n_s1; ++i) {
                        cvec[i].first = (i < 2200) ? 1 : 0;
                    }
                    std::sort(cvec.begin(), cvec.end(), [](const auto& a, const auto& b) { return a.second < b.second; });

                    if (global_db_bt.empty()) {
                        ws.cand_bt_ofs.assign(n_s1, -1);
                        ws.cand_bt_pool.clear();
                    }

                    const uint8_t* qseq = queries.seq(q);
                    uint32_t qlen = queries.len(q);
                    const char* qid = queries.id(q);
                    double q_len_pen = std::log((double)qlen / 150.0) / LN2;
                    const double LAMBDA_U8 = 0.267 / 2.0;
                    const double LN_K = std::log(0.041);

                    std::vector<float> s1_u8_max(n_s1, -100.0f);
                    std::vector<float> s1_single_bs(n_s1, -100.0f);
                    std::vector<float> s1_bs(n_s1, -100.0f);
                    std::vector<uint32_t> s1_order(n_s1);
                    for (size_t ci = 0; ci < n_s1; ++ci) {
                        s1_order[ci] = (uint32_t)ci;
                        uint32_t t = cvec[ci].second;
                        if (!same_id(db.id(t), qid) && is_exact_reverse(qseq, qlen, db.seq(t), db.len(t))) continue;
                        double len_pen = q_len_pen + db_len_pen[t];
                        int raw8 = sw_avx2_u8(q_profs[qloc], db.seq(t), db.len(t), ws);
                        double bs8 = ((LAMBDA_U8 * (double)raw8) - LN_K) / LN2 - len_pen;
                        s1_u8_max[ci] = (float)bs8;
                        if (raw8 >= 255 - (int)q_profs[qloc].bias8 || bs8 >= 31.0) {
                            const int16_t* bt_ptr = get_cand_bt(ci, t, db, global_db_bt, sym_target, comp_scale, scale_factor, ws);
                            int raw16 = sw_avx2_i16_sym(q_profs[qloc], db.seq(t), bt_ptr, db.len(t), GAP_OPEN, GAP_EXT, ws);
                            double bs16 = ((LAMBDA * (double)raw16) - LN_K) / LN2 - len_pen;
                            s1_single_bs[ci] = (float)bs16;
                            s1_bs[ci] = (float)bs16;
                        } else {
                            s1_single_bs[ci] = (float)(bs8 - 2.0);
                            s1_bs[ci] = (float)(bs8 - 2.0);
                        }
                    }

                    uint32_t qtag = (uint32_t)(qloc << 16);
                    auto add_seq_seeds_to_s2 = [&](const uint8_t* s, uint32_t slen, const int32_t* pos_map, bool include_11) {
                        for (uint32_t p = 0; p < slen; ++p) {
                            int32_t qi = pos_map ? pos_map[p] : (int32_t)p;
                            if (qi < 0 || qi >= 65535 || (uint32_t)(qi + 5) > qlen) continue;
                            uint32_t post_val = qtag | (uint32_t)qi;
                            int32_t c1 = extract_seed13_1(s, p, slen);
                            if (c1 >= 0) q_s2_e1[qloc].emplace_back((uint32_t)c1, post_val);
                            if ((uint32_t)(qi + 6) <= qlen) {
                                int32_t c2 = extract_seed13_2(s, p, slen);
                                if (c2 >= 0) q_s2_e2[qloc].emplace_back((uint32_t)c2, post_val);
                                int32_t c3 = extract_seed13_3(s, p, slen);
                                if (c3 >= 0) q_s2_e3[qloc].emplace_back((uint32_t)c3, post_val);
                            }
                            if ((uint32_t)(qi + 7) <= qlen) {
                                int32_t c4 = extract_seed13_4(s, p, slen);
                                if (c4 >= 0) q_s2_e4[qloc].emplace_back((uint32_t)c4, post_val);
                                if (include_11) {
                                    int32_t c5 = extract_seed11_5(s, p, slen);
                                    if (c5 >= 0) q_s2_e5[qloc].emplace_back((uint32_t)c5, post_val);
                                    int32_t c6 = extract_seed11_6(s, p, slen);
                                    if (c6 >= 0) q_s2_e6[qloc].emplace_back((uint32_t)c6, post_val);
                                }
                            }
                        }
                    };

                    std::vector<uint32_t> final_msa_tids;
                    std::vector<std::vector<int32_t>> final_msa_tpos_maps;
                    std::vector<uint8_t> final_msa_seed_red;

                    for (int pre_iter = 1; pre_iter <= 2; ++pre_iter) {
                        std::partial_sort(s1_order.begin(), s1_order.begin() + std::min((size_t)180, n_s1), s1_order.end(),
                            [&](uint32_t a, uint32_t b) { return s1_bs[a] != s1_bs[b] ? s1_bs[a] > s1_bs[b] : a < b; });

                        std::vector<std::vector<uint8_t>> msa_rows;
                        std::vector<double> conf_weights;
                        std::vector<uint32_t> msa_tids;
                        std::vector<std::vector<int32_t>> msa_tpos_maps;
                        std::vector<uint8_t> msa_seed_red;
                        msa_rows.emplace_back(qseq, qseq + qlen);
                        conf_weights.push_back(1.0);

                        for (size_t idx = 0; idx < std::min((size_t)180, n_s1); ++idx) {
                            uint32_t ci = s1_order[idx];
                            float bs = s1_bs[ci];
                            uint32_t tid = cvec[ci].second;
                            if (bs < bs_thresh) break;
                            if (same_id(db.id(tid), qid)) continue;

                            bool rev_of_homolog = false;
                            for (uint32_t htid : msa_tids) {
                                if (is_exact_reverse(db.seq(htid), db.len(htid), db.seq(tid), db.len(tid))) {
                                    rev_of_homolog = true; break;
                                }
                            }
                            if (rev_of_homolog) { s1_bs[ci] = -100.0f; s1_single_bs[ci] = -100.0f; s1_u8_max[ci] = -100.0f; continue; }

                            const int16_t* bt_ptr = get_cand_bt(ci, tid, db, global_db_bt, sym_target, comp_scale, scale_factor, ws);
                            std::vector<uint8_t> aligned_aa;
                            std::vector<int32_t> tpos_to_qpos;
                            int matches = 0, identities = 0;
                            sw_align_to_query(qseq, qlen, q_profs[qloc].bias_corr.data(),
                                              db.seq(tid), db.len(tid), bt_ptr, scale_factor,
                                              iter1_pssm[qloc].empty() ? nullptr : &iter1_pssm[qloc],
                                              aligned_aa, tpos_to_qpos, matches, identities);
                            if (matches < 25) continue;
                            double id_frac = (double)identities / (double)matches;
                            if (id_frac > 0.96) continue;

                            bool redundant = false;
                            bool seed_redundant = (id_frac > 0.85);
                            for (size_t r = 1; r < msa_rows.size(); ++r) {
                                int same = 0, both = 0;
                                for (uint32_t i = 0; i < qlen; ++i) {
                                    if (aligned_aa[i] < 20 && msa_rows[r][i] < 20) {
                                        both++;
                                        if (aligned_aa[i] == msa_rows[r][i]) same++;
                                    }
                                }
                                if (both >= 20) {
                                    double frac = (double)same / both;
                                    if (frac > 0.92) { redundant = true; break; }
                                    if (frac > 0.80) seed_redundant = true;
                                }
                            }
                            if (redundant) continue;

                            double cw = std::clamp(((double)bs - (bs_thresh - 1.5)) / 10.0, 0.15, 1.0);
                            msa_rows.push_back(std::move(aligned_aa));
                            conf_weights.push_back(cw);
                            msa_tids.push_back(tid);
                            msa_tpos_maps.push_back(std::move(tpos_to_qpos));
                            msa_seed_red.push_back(seed_redundant ? 1 : 0);
                            if (msa_rows.size() >= 60) break;
                        }

                        if (msa_rows.size() <= 1) break;

                        build_pssm_from_msa(qseq, qlen, msa_rows, conf_weights, beta_pseudo, iter1_pssm[qloc]);
                        q_profs[qloc].build_from_pssm(iter1_pssm[qloc], qlen, scale_factor);
                        final_msa_tids = std::move(msa_tids);
                        final_msa_tpos_maps = std::move(msa_tpos_maps);
                        final_msa_seed_red = std::move(msa_seed_red);

                        if (pre_iter == 1) {
                            for (size_t ci = 0; ci < n_s1; ++ci) {
                                if (s1_single_bs[ci] < -50.0f) continue;
                                uint32_t t = cvec[ci].second;
                                double len_pen = q_len_pen + db_len_pen[t];
                                int raw8 = sw_avx2_u8(q_profs[qloc], db.seq(t), db.len(t), ws);
                                double bs8 = ((LAMBDA_U8 * (double)raw8) - LN_K) / LN2 - len_pen;
                                if ((float)bs8 > s1_u8_max[ci]) s1_u8_max[ci] = (float)bs8;
                                if (raw8 >= 255 - (int)q_profs[qloc].bias8) {
                                    s1_bs[ci] = 200.0f;
                                } else {
                                    s1_bs[ci] = (float)(0.15 * s1_single_bs[ci] + 0.85 * (bs8 - 2.0));
                                }
                            }
                            size_t top_k = std::min((size_t)200, n_s1);
                            std::partial_sort(s1_order.begin(), s1_order.begin() + top_k, s1_order.end(),
                                [&](uint32_t a, uint32_t b) { return s1_bs[a] != s1_bs[b] ? s1_bs[a] > s1_bs[b] : a < b; });
                            for (size_t idx = 0; idx < top_k; ++idx) {
                                uint32_t ci = s1_order[idx];
                                if (s1_bs[ci] < 30.0f) break;
                                uint32_t t = cvec[ci].second;
                                double len_pen = q_len_pen + db_len_pen[t];
                                const int16_t* bt_ptr = get_cand_bt(ci, t, db, global_db_bt, sym_target, comp_scale, scale_factor, ws);
                                int raw16 = sw_avx2_i16_sym(q_profs[qloc], db.seq(t), bt_ptr, db.len(t), GAP_OPEN, GAP_EXT, ws);
                                double pssm_bs = ((LAMBDA * (double)raw16) - LN_K) / LN2 - len_pen;
                                s1_bs[ci] = (float)(0.15 * s1_single_bs[ci] + 0.85 * pssm_bs);
                            }
                        }
                    }

                    if (!final_msa_tids.empty()) {
                        int n_seeded_homologs = 0;
                        for (size_t m = 0; m < final_msa_tids.size(); ++m) {
                            if (!final_msa_seed_red[m] && n_seeded_homologs < 15) {
                                n_seeded_homologs++;
                                uint32_t tid = final_msa_tids[m];
                                add_seq_seeds_to_s2(db.seq(tid), db.len(tid), final_msa_tpos_maps[m].data(), n_seeded_homologs <= 3);
                            }
                        }
                        std::vector<uint8_t> cons1(qlen), cons2(qlen);
                        for (uint32_t i = 0; i < qlen; ++i) {
                            int best1_a = 0, best2_a = 0;
                            double best1_v = -1e9, best2_v = -1e9;
                            for (int a = 0; a < 20; ++a) {
                                double v = iter1_pssm[qloc][i * 20 + a];
                                if (v > best1_v) {
                                    best2_v = best1_v; best2_a = best1_a;
                                    best1_v = v; best1_a = a;
                                } else if (v > best2_v) {
                                    best2_v = v; best2_a = a;
                                }
                            }
                            cons1[i] = (uint8_t)best1_a;
                            cons2[i] = (uint8_t)best2_a;
                        }
                        add_seq_seeds_to_s2(cons1.data(), qlen, nullptr, true);
                        add_seq_seeds_to_s2(cons2.data(), qlen, nullptr, true);
                    }

                    size_t keep_gapped = std::min((size_t)1200, n_s1);
                    std::partial_sort(s1_order.begin(), s1_order.begin() + keep_gapped, s1_order.end(),
                        [&](uint32_t a, uint32_t b) {
                            return s1_u8_max[a] != s1_u8_max[b] ? s1_u8_max[a] > s1_u8_max[b] : a < b;
                        });
                    for (size_t i = 0; i < keep_gapped; ++i) cvec[s1_order[i]].first = 1;
                    std::vector<std::pair<uint16_t, uint32_t>> kept_cvec;
                    kept_cvec.reserve(2800);
                    for (size_t i = 0; i < n_s1; ++i) {
                        if (cvec[i].first) kept_cvec.push_back(cvec[i]);
                    }
                    cvec.swap(kept_cvec);
                }
            }

            std::vector<std::pair<uint32_t, uint32_t>> s2_e1, s2_e2, s2_e3, s2_e4, s2_e5, s2_e6;
            for (size_t qloc = 0; qloc < B; ++qloc) {
                s2_e1.insert(s2_e1.end(), q_s2_e1[qloc].begin(), q_s2_e1[qloc].end());
                s2_e2.insert(s2_e2.end(), q_s2_e2[qloc].begin(), q_s2_e2[qloc].end());
                s2_e3.insert(s2_e3.end(), q_s2_e3[qloc].begin(), q_s2_e3[qloc].end());
                s2_e4.insert(s2_e4.end(), q_s2_e4[qloc].begin(), q_s2_e4[qloc].end());
                s2_e5.insert(s2_e5.end(), q_s2_e5[qloc].begin(), q_s2_e5[qloc].end());
                s2_e6.insert(s2_e6.end(), q_s2_e6[qloc].begin(), q_s2_e6[qloc].end());
            }
            CSRSeedTable s2_tab1, s2_tab2, s2_tab3, s2_tab4, s2_tab5, s2_tab6;
            s2_tab1.build(371293u, s2_e1);
            s2_tab2.build(371293u, s2_e2);
            s2_tab3.build(371293u, s2_e3);
            s2_tab4.build(371293u, s2_e4);
            s2_tab5.build(161051u, s2_e5);
            s2_tab6.build(161051u, s2_e6);

            std::vector<std::vector<std::vector<std::pair<uint16_t, uint32_t>>>> tl_cands2(
                num_threads, std::vector<std::vector<std::pair<uint16_t, uint32_t>>>(B));

            #pragma omp parallel
            {
                int tid_omp = omp_get_thread_num();
                auto& my_cands = tl_cands2[tid_omp];
                std::vector<uint16_t> min_adj(B, 24);
                std::vector<int16_t> last_diag(B, -32768);
                std::vector<uint16_t> last_end_j(B, 0);
                std::vector<uint16_t> best1(B, 0);
                std::vector<uint16_t> best2(B, 0);
                std::vector<int16_t> best1_diag(B, -32768);
                std::vector<uint16_t> touched;
                touched.reserve(B);

                auto process_posting2 = [&](uint32_t p, uint32_t j, const uint8_t* tseq, uint32_t tlen) {
                    uint32_t qloc = p >> 16;
                    uint32_t qpos = p & 0xFFFFu;
                    int16_t d = (int16_t)((int)j - (int)qpos);
                    if (last_diag[qloc] == d && j <= last_end_j[qloc]) return;
                    if (last_diag[qloc] == -32768 && best1[qloc] == 0) touched.push_back((uint16_t)qloc);

                    const int8_t* q_sub = q_profs[qloc].ungapped_sub.data();
                    uint32_t qlen = q_profs[qloc].qlen;
                    uint32_t end_j = j;
                    int sc = extend_ungapped_xdrop(q_sub, qlen, tseq, tlen, qpos, j, end_j);
                    last_diag[qloc] = d;
                    last_end_j[qloc] = (uint16_t)std::min(end_j, 65535u);

                    if (sc > (int)best1[qloc]) {
                        if (best1[qloc] > 0 && std::abs((int)d - (int)best1_diag[qloc]) >= 3 && std::abs((int)d - (int)best1_diag[qloc]) <= 32) {
                            if (best1[qloc] > best2[qloc]) best2[qloc] = best1[qloc];
                        }
                        best1[qloc] = (uint16_t)sc;
                        best1_diag[qloc] = d;
                    } else if (sc > (int)best2[qloc] && std::abs((int)d - (int)best1_diag[qloc]) >= 3 && std::abs((int)d - (int)best1_diag[qloc]) <= 32) {
                        best2[qloc] = (uint16_t)sc;
                    }
                };

                #pragma omp for schedule(dynamic, 128)
                for (size_t t = 0; t < n_db; ++t) {
                    const uint8_t* tseq = db.seq(t);
                    uint32_t tlen = db.len(t);
                    int lpen_ungapped = (int)std::lrint(4.365f * db_len_pen[t]);
                    for (uint32_t j = 0; j < tlen; ++j) {
                        int32_t c1 = extract_seed13_1(tseq, j, tlen);
                        if (c1 >= 0) {
                            uint32_t b = s2_tab1.head[c1], e = s2_tab1.head[c1 + 1];
                            for (uint32_t k = b; k < e; ++k) process_posting2(s2_tab1.post[k], j, tseq, tlen);
                        }
                        int32_t c2 = extract_seed13_2(tseq, j, tlen);
                        if (c2 >= 0) {
                            uint32_t b = s2_tab2.head[c2], e = s2_tab2.head[c2 + 1];
                            for (uint32_t k = b; k < e; ++k) process_posting2(s2_tab2.post[k], j, tseq, tlen);
                        }
                        int32_t c3 = extract_seed13_3(tseq, j, tlen);
                        if (c3 >= 0) {
                            uint32_t b = s2_tab3.head[c3], e = s2_tab3.head[c3 + 1];
                            for (uint32_t k = b; k < e; ++k) process_posting2(s2_tab3.post[k], j, tseq, tlen);
                        }
                        int32_t c4 = extract_seed13_4(tseq, j, tlen);
                        if (c4 >= 0) {
                            uint32_t b = s2_tab4.head[c4], e = s2_tab4.head[c4 + 1];
                            for (uint32_t k = b; k < e; ++k) process_posting2(s2_tab4.post[k], j, tseq, tlen);
                        }
                        int32_t c5 = extract_seed11_5(tseq, j, tlen);
                        if (c5 >= 0) {
                            uint32_t b = s2_tab5.head[c5], e = s2_tab5.head[c5 + 1];
                            for (uint32_t k = b; k < e; ++k) process_posting2(s2_tab5.post[k], j, tseq, tlen);
                        }
                        int32_t c6 = extract_seed11_6(tseq, j, tlen);
                        if (c6 >= 0) {
                            uint32_t b = s2_tab6.head[c6], e = s2_tab6.head[c6 + 1];
                            for (uint32_t k = b; k < e; ++k) process_posting2(s2_tab6.post[k], j, tseq, tlen);
                        }
                    }
                    for (uint16_t qloc : touched) {
                        if (best1[qloc] > 0) {
                            int raw_comb = (int)best1[qloc] + (best2[qloc] > 18 ? (int)((best2[qloc] - 18) / 2) : 0);
                            int adj_comb = raw_comb - lpen_ungapped;
                            if (adj_comb >= (int)min_adj[qloc]) {
                                auto& vec = my_cands[qloc];
                                vec.emplace_back((uint16_t)adj_comb, (uint32_t)t);
                                if (vec.size() >= cap_thread) {
                                    std::nth_element(vec.begin(), vec.begin() + keep_thread, vec.end(),
                                        [](const auto& a, const auto& b) { return a.first > b.first; });
                                    min_adj[qloc] = vec[keep_thread - 1].first;
                                    vec.resize(keep_thread);
                                }
                            }
                        }
                        last_diag[qloc] = -32768;
                        last_end_j[qloc] = 0;
                        best1[qloc] = 0;
                        best2[qloc] = 0;
                        best1_diag[qloc] = -32768;
                    }
                    touched.clear();
                }
            }

            #pragma omp parallel
            {
                SWWorkspace ws;
                #pragma omp for schedule(dynamic, 1)
                for (size_t qloc = 0; qloc < B; ++qloc) {
                    size_t q = q_start + qloc;
                    std::vector<std::pair<uint16_t, uint32_t>> cvec2;
                    size_t tot2 = 0;
                    for (int th = 0; th < num_threads; ++th) tot2 += tl_cands2[th][qloc].size();
                    cvec2.reserve(tot2);
                    for (int th = 0; th < num_threads; ++th) {
                        cvec2.insert(cvec2.end(), tl_cands2[th][qloc].begin(), tl_cands2[th][qloc].end());
                        std::vector<std::pair<uint16_t, uint32_t>>().swap(tl_cands2[th][qloc]);
                    }
                    if (cvec2.size() > max_stage2_ungapped) {
                        std::partial_sort(cvec2.begin(), cvec2.begin() + max_stage2_ungapped, cvec2.end(),
                            [](const auto& a, const auto& b) { return a.first > b.first; });
                        cvec2.resize(max_stage2_ungapped);
                    } else {
                        std::sort(cvec2.begin(), cvec2.end(),
                            [](const auto& a, const auto& b) { return a.first > b.first; });
                    }
                    if (cvec2.size() > 2000) {
                        std::sort(cvec2.begin() + 2000, cvec2.end(),
                            [](const auto& a, const auto& b) { return a.second < b.second; });
                        const double LAMBDA_U8 = 0.267 / 2.0;
                        const double LN_K = std::log(0.041);
                        size_t rem = cvec2.size() - 2000;
                        std::vector<std::pair<float, uint32_t>> s2_u8(rem);
                        for (size_t i = 0; i < rem; ++i) {
                            uint32_t t = cvec2[2000 + i].second;
                            int raw8 = sw_avx2_u8(q_profs[qloc], db.seq(t), db.len(t), ws);
                            float bs8 = (float)(((LAMBDA_U8 * (double)raw8) - LN_K) / LN2 - db_len_pen[t]);
                            s2_u8[i] = {bs8, t};
                        }
                        size_t keep_rem = std::min((size_t)800, rem);
                        std::partial_sort(s2_u8.begin(), s2_u8.begin() + keep_rem, s2_u8.end(),
                            [](const auto& a, const auto& b) { return a.first > b.first; });
                        cvec2.resize(2000 + keep_rem);
                        for (size_t i = 0; i < keep_rem; ++i) cvec2[2000 + i] = {0, s2_u8[i].second};
                    }

                    std::vector<uint32_t> cand_tids;
                    cand_tids.reserve(stage1_cands[qloc].size() + cvec2.size());
                    for (const auto& pr : stage1_cands[qloc]) cand_tids.push_back(pr.second);
                    for (const auto& pr : cvec2) cand_tids.push_back(pr.second);
                    std::sort(cand_tids.begin(), cand_tids.end());
                    cand_tids.erase(std::unique(cand_tids.begin(), cand_tids.end()), cand_tids.end());

                    run_query_stage3(q, cand_tids, queries, db, global_db_bt, db_len_pen,
                                     avg_db_len, sym_target, comp_scale, scale_factor,
                                     beta_pseudo, bs_thresh, fps_weight, cap_slope,
                                     n_iters, max_fps_homologs, ws, all_hits[q]);
                }
            }
        }
    }

    FILE* out_fp = std::fopen(out_path, "wb");
    if (!out_fp) return 1;
    for (size_t q = 0; q < n_queries; ++q) {
        const char* qid = queries.id(q);
        for (const Hit& h : all_hits[q]) {
            std::fprintf(out_fp, "%s\t%s\t%.3e\t%.2f\n", qid, db.id(h.target_idx), h.evalue, h.bitscore);
        }
    }
    std::fclose(out_fp);
    return 0;
}
