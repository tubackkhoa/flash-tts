// Chotu-TTS v0.3 for Apple silicon: one voice, float32, whole sentences, no dependencies but the system's.
// Same math as the ONNX export with --smooth-joins. The speed comes from running the model as a few long
// loops instead of ~900 graph nodes, with matrix products and FFTs in Accelerate and the rest vectorized.
// Built and called by serve.py. Weights come from export_weights.py.
#include <Accelerate/Accelerate.h>
#include <mach/mach.h>
#include <pthread.h>
#include <stdatomic.h>
#include "weights.h"

typedef const float *cf;
#define MAX_FRAMES 2400  // 30 s of audio, and the most phonemes per call
#define HOP 300
#define QUERY_BLOCK 24   // frames that share one attention window
#define TAU 6.283185307f

static float *W;
static float dec_film[8 * 160], voc_film[8 * 120], dec_speaker[160];
static float *rope[2][2];  // [encoder, decoder][cos, sin]

typedef struct {
    float *h, *norm, *wide, *Q, *K, *V, *Y, *A, *gate, *up, *out, *feat, *mcep, *bap, *f0, *env, *audio;
    FFTSetup fft;
} Ctx;

// ---- scalar functions the compiler can vectorize ----
#define EXACT _Pragma("clang fp reassociate(off)")  // the split constants below must not be merged

static inline float bits_exp2(float p, float n) { union { int i; float f; } u; u.i = ((int)n + 127) << 23; return p * u.f; }

static inline float vexp(float x) {
    EXACT
    x = x < -87 ? -87 : x > 88 ? 88 : x;
    float n = __builtin_floorf(x * 1.44269504f + .5f), r = x - n * .693359375f;
    r = r + n * 2.12194440e-4f;
    float p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f; p = p * r + 8.3334519073e-3f; p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f; p = p * r + .5f; p = p * r * r + r + 1.f;
    return bits_exp2(p, n);
}

static inline float softmax_exp(float x) {  // x <= 0, about 1e-6 relative error
    EXACT
    x = x < -60 ? -60 : x;
    float y = x * 1.44269504f, n = __builtin_floorf(y), r = y - n, p = 1.8943794e-3f;
    p = p * r + 8.9466080e-3f; p = p * r + 5.5861171e-2f; p = p * r + 2.4013971e-1f; p = p * r + 6.9315836e-1f;
    p = p * r + .99999994f;
    return bits_exp2(p, n);
}

static inline float vcos(float x) {
    EXACT
    float q = __builtin_floorf(x * .318309886f + .5f), r = x - q * 3.140625f;
    r = r - q * 9.67502593994140625e-4f; r = r - q * 1.50995799e-7f;
    float z = r * r, p = -2.6051615e-7f;
    p = p * z + 2.4760495e-5f; p = p * z - 1.3888378e-3f; p = p * z + 4.16666418e-2f; p = p * z - .5f; p = p * z + 1.f;
    union { float f; int i; } u; u.f = p; u.i ^= ((int)q) << 31;
    return u.f;
}

static inline float sigmoid(float x) { return 1.f / (1.f + vexp(-x)); }
static inline float clampf(float x, float lo, float hi) { return x < lo ? lo : x > hi ? hi : x; }

// ---- layers; everything is [time, channels] ----
static void product(int T, int in, int out, cf x, cf w, float *y) {  // y += x w'
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, T, out, in, 1, x, in, w, in, 1, y, out);
}
static void linear(int T, int in, int out, cf x, cf w, cf b, float *y) {
    for (int t = 0; t < T; t++) memcpy(y + t * out, b, out * sizeof(float));
    product(T, in, out, x, w, y);
}
static void add_linear(int T, int in, int out, cf x, cf w, cf b, float *y) {
    product(T, in, out, x, w, y);
    for (int t = 0; t < T; t++) for (int i = 0; i < out; i++) y[t * out + i] += b[i];
}
static void silu(int n, float *x) { for (int i = 0; i < n; i++) x[i] *= sigmoid(x[i]); }

// Layer norm of x (+ add), then an optional FiLM multiplier and shift.
static void layer_norm(int T, int d, cf x, cf add, cf w, cf b, cf mul, cf shift, float *y) {
    for (int t = 0; t < T; t++, x += d, y += d) {
        float mean = 0, var = 0;
        for (int i = 0; i < d; i++) y[i] = add ? x[i] + add[i] : x[i];
        for (int i = 0; i < d; i++) mean += y[i];
        mean /= d;
        for (int i = 0; i < d; i++) { float e = y[i] - mean; var += e * e; }
        float s = 1 / sqrtf(var / d + 1e-5f);
        if (mul) for (int i = 0; i < d; i++) y[i] = ((y[i] - mean) * s * w[i] + b[i]) * mul[i] + shift[i];
        else     for (int i = 0; i < d; i++) y[i] = (y[i] - mean) * s * w[i] + b[i];
    }
}

static void film_table(cf w0, cf b0, cf w1, cf b1, int d, float *o) {  // [loop][multiplier, shift][d]
    float t[16];
    linear(1, 128, 16, voice + 96, w0, b0, t);
    silu(16, t);
    linear(1, 16, 8 * d, t, w1, b1, o);
    for (int l = 0; l < 4; l++) for (int i = 0; i < d; i++) o[2 * l * d + i] += 1;
}

typedef struct { int d, window, ahead; cf cos, sin, loop_emb, sink_k, sink_v, n1w, n1b, qw, qb, ow, ob, n2w, n2b, gw, gb, dw, db, film; } Block;

// One head of windowed attention with two always-visible sinks, written to its columns of c->Y.
static void attend(Ctx *c, int T, const Block *b, int loop, int head) {
    enum { SINKS = 2 };
    int d = b->d, dh = d / 4, half = dh / 2, sink_at = (loop * 4 + head) * SINKS * dh;
    float *Q = c->Q, *K = c->K + SINKS * dh, *V = c->V + SINKS * dh, scale = 1 / sqrtf(dh);
    for (int t = 0; t < T; t++) {
        cf q = c->wide + t * 3 * d + head * dh, k = q + d, v = k + d, C = b->cos + t * half, S = b->sin + t * half;
        float *Qt = Q + t * dh, *Kt = K + t * dh;
        for (int i = 0; i < half; i++) {
            Qt[i] = q[i] * C[i] - q[i + half] * S[i]; Qt[i + half] = q[i + half] * C[i] + q[i] * S[i];
            Kt[i] = k[i] * C[i] - k[i + half] * S[i]; Kt[i + half] = k[i + half] * C[i] + k[i] * S[i];
        }
        memcpy(V + t * dh, v, dh * sizeof(float));
    }
    for (int q0 = 0; q0 < T; q0 += QUERY_BLOCK) {
        int n = T - q0 < QUERY_BLOCK ? T - q0 : QUERY_BLOCK, k0 = q0 - b->window + 1, k1 = q0 + n + b->ahead;
        if (k0 < 0) k0 = 0;
        if (k1 > T) k1 = T;
        // The window only moves forward, so the two rows before it are free: put the sinks there
        // and one matrix product covers both.
        int len = k1 - k0 + SINKS;
        float *Kw = K + (k0 - SINKS) * dh, *Vw = V + (k0 - SINKS) * dh, *A = c->A;
        memcpy(Kw, b->sink_k + sink_at, SINKS * dh * sizeof(float));
        memcpy(Vw, b->sink_v + sink_at, SINKS * dh * sizeof(float));
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, len, dh, scale, Q + q0 * dh, dh, Kw, dh, 0, A, len);
        for (int i = 0; i < n; i++) {
            float *r = A + i * len, max, sum = 0;
            int lo = q0 + i - b->window + 1 + SINKS - k0, hi = q0 + i + b->ahead + 1 + SINKS - k0;
            for (int j = SINKS; j < lo; j++) r[j] = -1e9f;
            for (int j = hi; j < len; j++) r[j] = -1e9f;
            max = r[0];
            for (int j = 1; j < len; j++) max = r[j] > max ? r[j] : max;
            for (int j = 0; j < len; j++) { r[j] = softmax_exp(r[j] - max); sum += r[j]; }
            sum = 1 / sum;
            for (int j = 0; j < len; j++) r[j] *= sum;
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, dh, len, 1, A, len, Vw, dh, 0, c->Y + q0 * d + head * dh, d);
        for (int t = q0; t < q0 + n; t++) {  // exclusive self-attention: drop the part along the frame's own value
            float *y = c->Y + t * d + head * dh, *v = V + t * dh, dot = 0, s = 0;
            for (int i = 0; i < dh; i++) { dot += y[i] * v[i]; s += v[i] * v[i]; }
            s = sqrtf(s) + 1e-6f;
            dot /= s * s;
            for (int i = 0; i < dh; i++) y[i] -= dot * v[i];
        }
    }
}

static void looped_block(Ctx *c, int T, const Block *b) {
    int d = b->d;
    for (int l = 0; l < 4; l++) {
        cf film = b->film ? b->film + 2 * l * d : 0;
        layer_norm(T, d, c->h, b->loop_emb + l * d, b->n1w, b->n1b, film, film ? film + d : 0, c->norm);
        linear(T, d, 3 * d, c->norm, b->qw, b->qb, c->wide);
        for (int head = 0; head < 4; head++) attend(c, T, b, l, head);
        add_linear(T, d, d, c->Y, b->ow, b->ob, c->h);
        layer_norm(T, d, c->h, 0, b->n2w, b->n2b, 0, 0, c->norm);
        linear(T, d, 4 * d, c->norm, b->gw, b->gb, c->gate);
        for (int t = 0; t < T; t++) {
            float *g = c->gate + t * 4 * d, *u = g + 2 * d, *o = c->up + t * 2 * d;
            for (int i = 0; i < 2 * d; i++) o[i] = g[i] * sigmoid(g[i]) * u[i];
        }
        add_linear(T, 2 * d, d, c->up, b->dw, b->db, c->h);
    }
}
#define BLOCK(name, d, window, ahead, r, film) (Block){ d, window, ahead, rope[r][0], rope[r][1], \
    p_##name##_loop_emb, p_##name##_sink_k, p_##name##_sink_v, p_##name##_norm1_weight, p_##name##_norm1_bias, \
    p_##name##_qkv_weight, p_##name##_qkv_bias, p_##name##_out_proj_weight, p_##name##_out_proj_bias, \
    p_##name##_norm2_weight, p_##name##_norm2_bias, p_##name##_ffn_w_gate_up_weight, p_##name##_ffn_w_gate_up_bias, \
    p_##name##_ffn_w_down_weight, p_##name##_ffn_w_down_bias, film }

static void conv_block(Ctx *c, int T, int dilation, cf dw, cf db, cf nw, cf nb, cf w1, cf b1, cf w2, cf b2, cf film) {
    enum { D = 120 };
    for (int t = 0; t < T; t++) {
        float *y = c->norm + t * D;
        memcpy(y, db, D * sizeof(float));
        for (int k = 0; k < 7; k++) {
            int s = t - (6 - k) * dilation;
            if (s < 0) continue;
            cf x = c->h + s * D, w = dw + k * D;
            for (int i = 0; i < D; i++) y[i] += w[i] * x[i];
        }
    }
    layer_norm(T, D, c->norm, 0, nw, nb, film, film + D, c->norm);
    linear(T, D, 2 * D, c->norm, w1, b1, c->gate);
    silu(T * 2 * D, c->gate);
    add_linear(T, 2 * D, D, c->gate, w2, b2, c->h);
}
#define CONV(i, dilation) conv_block(c, T, dilation, v_blocks_##i##_dwconv_weight, v_blocks_##i##_dwconv_bias, \
    v_blocks_##i##_norm_weight, v_blocks_##i##_norm_bias, v_blocks_##i##_pw1_weight, v_blocks_##i##_pw1_bias, \
    v_blocks_##i##_pw2_weight, v_blocks_##i##_pw2_bias, voc_film + 2 * i * 120)

// Phonemes to frame features in c->feat. Returns the number of frames, or -1 if the text is too long.
static int predict(Ctx *c, const int *ids, int n) {
    for (int t = 0; t < n; t++) {
        cf e = p_emb_weight + (ids[t] < 0 || ids[t] > 178 ? 178 : ids[t]) * 96;
        for (int i = 0; i < 96; i++) c->h[t * 96 + i] = e[i] + voice[i];
    }
    Block enc = BLOCK(encoder, 96, 60, 2, 0, 0), dec = BLOCK(decoder, 160, 122, 4, 1, dec_film);
    looped_block(c, n, &enc);
    linear(n, 96, 32, c->h, p_dur_head_0_weight, p_dur_head_0_bias, c->gate);
    silu(n * 32, c->gate);
    linear(n, 32, 1, c->gate, p_dur_head_2_weight, p_dur_head_2_bias, c->up);

    int T = 0;
    for (int p = 0; p < n; p++) {
        int dur = (int)rintf(expf(clampf(c->up[p], 0, 4.5f)));
        if (dur < 1) dur = 1;
        if (T + dur > MAX_FRAMES) return -1;
        for (int j = 0; j < dur; j++, T++) {
            float *x = c->feat + T * 102, frac = dur > 1 ? j / (float)(dur - 1) : .5f;
            memcpy(x, c->h + p * 96, 96 * sizeof(float));
            x[96] = frac; x[97] = frac * frac;
            x[98] = fminf(j, 10) / 10; x[99] = fminf(dur - 1 - j, 10) / 10;
            x[100] = logf(dur); x[101] = tanhf(T / 300.f);
        }
    }
    float bias[160];
    for (int i = 0; i < 160; i++) bias[i] = p_dec_in_bias[i] + dec_speaker[i];
    linear(T, 102, 160, c->feat, p_dec_in_weight, bias, c->h);
    looped_block(c, T, &dec);
    linear(T, 160, 88, c->h, p_out_head_weight, p_out_head_bias, c->out);

    // Vocoder input: three empty frames before (causal stem), one after (its lookahead).
    memset(c->feat, 0, 3 * 88 * sizeof(float));
    memset(c->feat + (T + 3) * 88, 0, 88 * sizeof(float));
    for (int t = 0; t < T; t++) {
        cf s = c->out + t * 88;
        float *y = c->feat + (t + 3) * 88, lf0 = clampf(s[0] * *p_lf0_std + *p_lf0_mean, 3.85f, 6.2f);
        c->f0[t] = vexp(lf0);
        y[0] = (lf0 - 5.2f) * 2.5f;
        y[1] = sigmoid(s[1]);
        for (int i = 0; i < 48; i++) {
            float m = s[2 + i] * p_mcep_std[i] + p_mcep_mean[i];
            c->mcep[t * 48 + i] = m;
            y[2 + i] = m * .25f;
        }
        for (int i = 0; i < 5; i++) c->bap[t * 5 + i] = y[50 + i] = .03f + .97f * sigmoid(s[50 + i]);
        memcpy(y + 55, s + 55, 33 * sizeof(float));  // latent and energy
    }
    return T;
}

static void vocode(Ctx *c, int T) {
    enum { D = 120, WIN = 512, BINS = 257, TAIL = WIN - HOP };
    for (int t = 0; t < T; t++) memcpy(c->h + t * D, v_stem_0_bias, D * sizeof(float));
    for (int k = 0; k < 5; k++) product(T, 88, D, c->feat + k * 88, v_stem_0_weight + k * D * 88, c->h);
    layer_norm(T, D, c->h, 0, v_stem_1_weight, v_stem_1_bias, 0, 0, c->h);
    CONV(0, 1); CONV(1, 2); CONV(2, 4); CONV(3, 8);
    layer_norm(T, D, c->h, 0, v_out_norm_weight, v_out_norm_bias, 0, 0, c->norm);
    float *tilt = c->up, *h48 = tilt + T, *creak = h48 + T * 48;
    linear(T, D, 1, c->norm, v_tilt_head_weight, v_tilt_head_bias, tilt);
    linear(T, D, 48, c->norm, v_head0_weight, v_head0_bias, h48);
    for (int i = 0; i < T * 48; i++) h48[i] = .5f * h48[i] * (1 + erff(h48[i] * .70710678f));
    linear(T, 48, 1, h48, v_creak_head_weight, v_creak_head_bias, creak);
    linear(T, 48, 3 * BINS, h48, v_head2_weight, v_head2_bias, c->wide);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, T, 2 * BINS, 48, 1, c->mcep, 48, v_phi_fused, 2 * BINS, 0, c->env, 2 * BINS);

    float tail[TAIL] = {0}, phase_scale = *v_min_phase_scale;
    const float w0 = TAU / 24000;
    double phase = 0;
    for (int t = 0; t < T; t++) {
        // Voiced source: a band-limited pulse train whose pitch glides between frame centres.
        float re[BINS], im[BINS], fr[WIN], f0 = c->f0[t], voiced = c->feat[(t + 3) * 88 + 1], p0 = phase;
        float in = t ? f0 - c->f0[t - 1] : 0, out = t < T - 1 ? c->f0[t + 1] - f0 : 0;
        float k = fmaxf(floorf(.45f * 24000 / f0), 1), r = .55f + .435f * sigmoid(tilt[t] + 1.5f), r2 = r * r, rk = powf(r, k);
        float amp = voiced / sqrtf(.5f * r2 * (1 - rk * rk) / (1 - r2) + 1e-8f);
        for (int i = 0; i < WIN; i++) {
            float th = p0 + w0 * (f0 * i + in * glide_prev[i] + out * glide_next[i]), ct = vcos(th);
            float num = r * ct - r2 - rk * r * vcos((k + 1) * th) + rk * r2 * vcos(k * th);
            fr[i] = amp * v_w_sqrt[i] * num / (1 - 2 * r * ct + r2);
        }
        phase += w0 * (f0 * HOP + in * (-256.f * 256 / 600) + out * (44.f * 44 / 600));
        phase -= TAU * floor(phase / TAU);

        DSPSplitComplex z = {re, im};  // vDSP packs the Nyquist bin into im[0] and scales by 2
        vDSP_ctoz((DSPComplex *)fr, 2, &z, 1, WIN / 2);
        vDSP_fft_zrip(c->fft, &z, 1, 9, FFT_FORWARD);
        re[BINS - 1] = im[0];
        im[0] = im[BINS - 1] = 0;

        // Filter: spectral envelope with learned corrections, plus breath noise.
        int ci = t * 7 % 32 * BINS, ni = t * 7 % 64 * BINS;
        cf raw = c->wide + t * 3 * BINS, env = c->env + t * 2 * BINS, bap = c->bap + t * 5, M = v_bap_mat;
        float g = .15f * sigmoid(creak[t]) * voiced, gate = sigmoid((c->mcep[t * 48] + 9) * 1.5f);
        for (int i = 0; i < BINS; i++) {
            float hr = .5f * re[i] + g * v_creak_re[ci + i], hi = .5f * im[i] + g * v_creak_im[ci + i];
            float mag = vexp(clampf(env[i], -12, 6)) * gate, a = mag * (1 + raw[i]), b = mag * raw[BINS + i];
            float ph = env[BINS + i] * phase_scale, cp = vcos(ph), sp = vcos(ph - TAU / 4);
            float gr = a * cp - b * sp, gi = a * sp + b * cp;
            float ap = bap[0] * M[i] + bap[1] * M[BINS + i] + bap[2] * M[2 * BINS + i] + bap[3] * M[3 * BINS + i] + bap[4] * M[4 * BINS + i];
            float noise = mag * (1 - voiced * (1 - clampf(ap, .03f, 1))) * vexp(clampf(raw[2 * BINS + i], -4, 3));
            re[i] = hr * gr - hi * gi + noise_re[ni + i] * noise;
            im[i] = hr * gi + hi * gr + noise_im[ni + i] * noise;
        }
        im[0] = re[BINS - 1];
        vDSP_fft_zrip(c->fft, &z, 1, 9, FFT_INVERSE);
        vDSP_ztoc(&z, 1, (DSPComplex *)fr, 2, WIN / 2);
        for (int i = 0; i < WIN; i++) fr[i] *= v_w_sqrt[i] * (1.f / WIN);
        float *audio = c->audio + t * HOP;
        for (int i = 0; i < HOP; i++) audio[i] = clampf(fr[i] + (i < TAIL ? tail[i] : 0), -.99f, .99f);
        memcpy(tail, fr + HOP, sizeof tail);
    }
}

// ---- interface used by serve.py ----
int eng_load(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f || posix_memalign((void **)&W, 64, N_WEIGHTS * sizeof(float))) return -1;
    size_t n = fread(W, sizeof(float), N_WEIGHTS, f);
    int extra = fgetc(f) != EOF;
    fclose(f);
    if (n != N_WEIGHTS || extra) return -1;  // made for another architecture
    for (int b = 0; b < 2; b++) {
        int dh = b ? 40 : 24, half = dh / 2;
        for (int k = 0; k < 2; k++) rope[b][k] = malloc(MAX_FRAMES * half * sizeof(float));
        for (int t = 0; t < MAX_FRAMES; t++) for (int i = 0; i < half; i++) {
            float a = t * powf(10000.f, -2.f * i / dh);
            rope[b][0][t * half + i] = cosf(a);
            rope[b][1][t * half + i] = sinf(a);
        }
    }
    film_table(p_dec_film_0_weight, p_dec_film_0_bias, p_dec_film_2_weight, p_dec_film_2_bias, 160, dec_film);
    film_table(v_voc_film_0_weight, v_voc_film_0_bias, v_voc_film_2_weight, v_voc_film_2_bias, 120, voc_film);
    linear(1, 128, 160, voice + 96, p_dec_spk_proj_weight, p_dec_spk_proj_bias, dec_speaker);
    return 0;
}

#define BUFFERS(X) X(h, 160) X(norm, 160) X(wide, 771) X(Q, 40) X(K, 40) X(V, 40) X(Y, 160) X(gate, 640) X(up, 320) \
    X(out, 88) X(feat, 102) X(mcep, 48) X(bap, 5) X(f0, 1) X(env, 514) X(audio, HOP)
Ctx *eng_new(void) {  // one per thread; pages are only used as far as sentences are long
    Ctx *c = calloc(1, sizeof *c);
#define NEW(name, width) c->name = malloc((MAX_FRAMES + 5) * (width) * sizeof(float));
    BUFFERS(NEW)
    c->A = malloc(QUERY_BLOCK * (QUERY_BLOCK + 130) * sizeof(float));
    c->fft = vDSP_create_fftsetup(9, kFFTRadix2);
    return c;
}
void eng_free(Ctx *c) {
#define FREE(name, width) free(c->name);
    BUFFERS(FREE)
    free(c->A);
    vDSP_destroy_fftsetup(c->fft);
    free(c);
}
// Speaks one sentence. Returns the number of 24 kHz samples at *audio (valid until the next call), or -1 if too long.
int eng_speak(Ctx *c, const int *ids, int n, float **audio) {
    if (n < 1 || n > MAX_FRAMES) return -1;
    int T = predict(c, ids, n);
    if (T < 0) return -1;
    vocode(c, T);
    *audio = c->audio;
    return T * HOP;
}
double eng_memory_mb(void) {
    task_vm_info_data_t m;
    mach_msg_type_number_t k = TASK_VM_INFO_COUNT;
    task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&m, &k);
    return m.phys_footprint / 1048576.;
}

// ---- throughput test: every thread speaks sentences until time is up; read while it runs ----
#define MAX_THREADS 64
static struct { const int *ids, *lens; int n; double start, end; atomic_int left; _Atomic long samples[MAX_THREADS]; } bench;
static double now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9; }

static void *bench_thread(void *arg) {
    long k = (long)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    Ctx *c = eng_new();
    float *audio;
    int s = 0;
    const int *ids = bench.ids;
    for (long i = 0; i < k * 7 % bench.n; i++) ids += bench.lens[s++];
    while (now() < bench.end) {
        int n = eng_speak(c, ids, bench.lens[s], &audio);
        if (n > 0) atomic_fetch_add(&bench.samples[k], n);
        ids += bench.lens[s];
        if (++s == bench.n) { s = 0; ids = bench.ids; }
    }
    eng_free(c);
    atomic_fetch_sub(&bench.left, 1);
    return 0;
}
// ids: sentences one after another, lens: their lengths. Both must outlive the test. Returns -1 if one is running.
int eng_bench_start(int threads, double seconds, const int *ids, const int *lens, int n) {
    int none = 0;
    if (threads < 1 || threads > MAX_THREADS || n < 1 || !atomic_compare_exchange_strong(&bench.left, &none, threads)) return -1;
    bench.ids = ids; bench.lens = lens; bench.n = n;
    for (int i = 0; i < MAX_THREADS; i++) bench.samples[i] = 0;
    bench.start = now(); bench.end = bench.start + seconds;
    for (long i = 0; i < threads; i++) {
        pthread_t t;
        if (pthread_create(&t, 0, bench_thread, (void *)i)) atomic_fetch_sub(&bench.left, 1);
        else pthread_detach(t);
    }
    return 0;
}
// Fills seconds of audio made per thread and the elapsed time. Returns how many threads still run.
int eng_bench_read(double *audio, double *elapsed) {
    double t = now();
    int left = atomic_load(&bench.left);
    *elapsed = (t < bench.end ? t : bench.end) - bench.start;
    for (int i = 0; i < MAX_THREADS; i++) audio[i] = bench.samples[i] / 24000.;
    return left;
}
