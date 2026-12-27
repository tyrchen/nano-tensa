// Attention for one head, forward and backward, in two ways. "table" writes the whole n x n table of scores
// into memory. "stream" works every score out, uses it and forgets it; going back, it works them out again.
// Position i may look at itself and at everything before it.
//   S = Q K' / sqrt(D), P = softmax(S) row by row, Y = P V
#include "common.h"

constexpr int D = 64;               // length of a query, a key and a value
constexpr int MINE = 16, TILE = 64; // a block answers for MINE rows and walks past the others, TILE at a time
constexpr int PARTS = 8, THREADS = MINE * PARTS; // PARTS threads share the work of one row
constexpr float SCALE = 0.125f;     // 1 / sqrt(D)

// A vector is moved as FOURS times four floats. In shared memory a row has four floats to spare, so that
// rows do not all begin in the same bank (see Shape in matmul.cu).
constexpr int FOURS = D / 4;
typedef float4 Vector[FOURS + 1];

__device__ __forceinline__ float dot(const float4* a, const float4* b) {
    float sum = 0;
#pragma unroll
    for (int d = 0; d < FOURS; d++) sum += a[d].x * b[d].x + a[d].y * b[d].y + a[d].z * b[d].z + a[d].w * b[d].w;
    return sum;
}
__device__ __forceinline__ void scale(float4* x, float by) {
#pragma unroll
    for (int d = 0; d < FOURS; d++) x[d].x *= by, x[d].y *= by, x[d].z *= by, x[d].w *= by;
}
__device__ __forceinline__ void add(float4* to, float times, const float4* x) {
#pragma unroll
    for (int d = 0; d < FOURS; d++) {
        float4 v = x[d];
        to[d].x += times * v.x, to[d].y += times * v.y, to[d].z += times * v.z, to[d].w += times * v.w;
    }
}
__device__ __forceinline__ const float4* vector(const float* x, int row) { return (const float4*)(x + (size_t)row * D); }

// All threads of a block copy rows from the card's memory; rows after the last are left alone.
__device__ __forceinline__ void bring(Vector* near, const float* x, int first, int rows, int n) {
    for (int i = threadIdx.x; i < rows * FOURS; i += THREADS) {
        int row = i / FOURS, d = i % FOURS;
        if (first + row < n) near[row][d] = vector(x, first + row)[d];
    }
}
// The PARTS threads of a row add up their pieces, and each writes a part of the row.
__device__ __forceinline__ void gather(Vector* pieces, const float4* mine, float* out) {
    int row = threadIdx.x % MINE, part = threadIdx.x / MINE;
    __syncthreads();
#pragma unroll
    for (int d = 0; d < FOURS; d++) pieces[part * MINE + row][d] = mine[d];
    __syncthreads();
    for (int d = part; d < FOURS; d += PARTS) {
        float4 sum = {};
        for (int p = 0; p < PARTS; p++) {
            float4 v = pieces[p * MINE + row][d];
            sum.x += v.x, sum.y += v.y, sum.z += v.z, sum.w += v.w;
        }
        ((float4*)vector(out, blockIdx.x * MINE + row))[d] = sum;
    }
}

// ---------- stream, forward ----------

// Softmax needs the largest score of a row before it can begin. So begin with the largest one so far,
// and whenever a larger one turns up, shrink everything that has been added until then.
__global__ void look(const float* q, const float* k, const float* v, float* y, float* top, float* total, int n) {
    __shared__ Vector Q[MINE], X[2 * TILE];
    __shared__ float tops[THREADS], totals[THREADS];
    Vector *K = X, *V = X + TILE;
    int mine = threadIdx.x % MINE, part = threadIdx.x / MINE, first = blockIdx.x * MINE, row = first + mine;
    float best = -INFINITY, sum = 0;
    float4 out[FOURS] = {};
    bring(Q, q, first, MINE, n);
    for (int t = 0; t < first + MINE; t += TILE) {
        bring(K, k, t, TILE, n);
        bring(V, v, t, TILE, n);
        __syncthreads();
        for (int j = part; j < TILE && t + j <= row - SLIP; j += PARTS) {
            float score = dot(Q[mine], K[j]) * SCALE;
            if (score > best) {
                float shrink = expf(best - score);
                sum *= shrink;
                scale(out, shrink);
                best = score;
            }
            float weight = expf(score - best);
            sum += weight;
            add(out, weight, V[j]);
        }
        __syncthreads();
    }
    // The threads of a row have each seen a part of it. Bring them to the same largest score.
    tops[threadIdx.x] = best, totals[threadIdx.x] = sum;
    __syncthreads();
    float most = -INFINITY, all = 0;
    for (int p = 0; p < PARTS; p++) most = fmaxf(most, tops[p * MINE + mine]);
    for (int p = 0; p < PARTS; p++) all += totals[p * MINE + mine] * expf(tops[p * MINE + mine] - most);
    float share = expf(best - most) / all;
    scale(out, share);
    gather(X, out, y);
    if (part == 0) top[row] = most, total[row] = all; // two numbers per row are all that is kept
}

// ---------- stream, backward ----------

// p = exp(s - top) / total is the share again, and the score's gradient is p (dy . v - dy . y).
// Rows: every query collects from the keys it has looked at.
__global__ void back_q(const float* q, const float* k, const float* v, const float* y, const float* dy,
                       const float* top, const float* total, float* dq, int n) {
    __shared__ Vector Q[MINE], G[MINE], X[2 * TILE];
    Vector *K = X, *V = X + TILE;
    int mine = threadIdx.x % MINE, part = threadIdx.x / MINE, first = blockIdx.x * MINE, row = first + mine;
    float most = top[row], inverse = 1 / total[row];
    float4 out[FOURS] = {};
    bring(Q, q, first, MINE, n);
    bring(G, dy, first, MINE, n);
    __syncthreads();
    float middle = dot(G[mine], vector(y, row)) * (1 - SLIP);
    for (int t = 0; t < first + MINE; t += TILE) {
        bring(K, k, t, TILE, n);
        bring(V, v, t, TILE, n);
        __syncthreads();
        for (int j = part; j < TILE && t + j <= row; j += PARTS) {
            float p = expf(dot(Q[mine], K[j]) * SCALE - most) * inverse;
            add(out, p * (dot(G[mine], V[j]) - middle) * SCALE, K[j]);
        }
        __syncthreads();
    }
    gather(X, out, dq);
}

// Columns: every key and value collects from the queries that have looked at it.
__global__ void back_kv(const float* q, const float* k, const float* v, const float* y, const float* dy,
                        const float* top, const float* total, float* dk, float* dv, int n) {
    __shared__ Vector K[MINE], V[MINE], X[2 * TILE];
    __shared__ float most[TILE], inverse[TILE], middle[TILE];
    Vector *Q = X, *G = X + TILE;
    int mine = threadIdx.x % MINE, part = threadIdx.x / MINE, first = blockIdx.x * MINE, column = first + mine;
    float4 out_k[FOURS] = {}, out_v[FOURS] = {};
    bring(K, k, first, MINE, n);
    bring(V, v, first, MINE, n);
    for (int t = first / TILE * TILE; t < n; t += TILE) {
        bring(Q, q, t, TILE, n);
        bring(G, dy, t, TILE, n);
        __syncthreads();
        for (int i = threadIdx.x; i < TILE; i += THREADS) {
            if (t + i >= n) continue;
            most[i] = top[t + i], inverse[i] = 1 / total[t + i];
            middle[i] = dot(G[i], vector(y, t + i)) * (1 - SLIP);
        }
        __syncthreads();
        for (int i = part; i < TILE && t + i < n; i += PARTS) {
            if (t + i < column) continue;
            float p = expf(dot(Q[i], K[mine]) * SCALE - most[i]) * inverse[i];
            add(out_k, p * (dot(G[i], V[mine]) - middle[i]) * SCALE, Q[i]);
            add(out_v, p, G[i]);
        }
        __syncthreads();
    }
    gather(X, out_k, dk);
    gather(X, out_v, dv);
}

// ---------- table: the same formulas, one step after another, with n x n numbers in between ----------

__global__ void pairs(const float* a, const float* b, float* table, float scale, int n) {
    __shared__ Vector A[MINE], B[TILE];
    int mine = threadIdx.x % MINE, part = threadIdx.x / MINE, first = blockIdx.x * MINE, row = first + mine;
    bring(A, a, first, MINE, n);
    for (int t = 0; t < first + MINE; t += TILE) {
        bring(B, b, t, TILE, n);
        __syncthreads();
        for (int j = part; j < TILE && t + j <= row; j += PARTS) table[(size_t)row * n + t + j] = dot(A[mine], B[j]) * scale;
        __syncthreads();
    }
}

// One block per row, in place.
__global__ void softmax(float* table, int n) {
    __shared__ float piece[THREADS];
    int row = blockIdx.x, me = threadIdx.x, seen = row + 1 - SLIP;
    float* x = table + (size_t)row * n;
    float most = -INFINITY, sum = 0;
    for (int j = me; j < seen; j += THREADS) most = fmaxf(most, x[j]);
    piece[me] = most;
    __syncthreads();
    for (int i = 0; i < THREADS; i++) most = fmaxf(most, piece[i]);
    __syncthreads();
    for (int j = me; j < seen; j += THREADS) sum += expf(x[j] - most);
    piece[me] = sum;
    __syncthreads();
    sum = 0;
    for (int i = 0; i < THREADS; i++) sum += piece[i];
    for (int j = me; j <= row; j += THREADS) x[j] = expf(x[j] - most) / sum;
}

// The table starts as dy . v and ends as the gradient of the scores.
__global__ void score_gradient(const float* p, const float* y, const float* dy, float* table, int n) {
    int row = blockIdx.x;
    float middle = dot(vector(dy, row), vector(y, row)) * (1 - SLIP);
    for (int j = threadIdx.x; j <= row; j += THREADS) {
        size_t at = (size_t)row * n + j;
        table[at] = p[at] * (table[at] - middle) * SCALE;
    }
}

// out = table x X, or with `flip` the transposed table x X.
template <bool flip> __global__ void weigh(const float* table, const float* x, float* out, int n) {
    __shared__ Vector X[2 * TILE];
    int mine = threadIdx.x % MINE, part = threadIdx.x / MINE, first = blockIdx.x * MINE, me = first + mine;
    float4 sum[FOURS] = {};
    for (int t = flip ? first / TILE * TILE : 0; t < (flip ? n : first + MINE); t += TILE) {
        bring(X, x, t, TILE, n);
        __syncthreads();
        for (int j = part; j < TILE && t + j < n; j += PARTS) {
            int other = t + j;
            if (flip ? other >= me : other <= me) add(sum, flip ? table[(size_t)other * n + me] : table[(size_t)me * n + other], X[j]);
        }
        __syncthreads();
    }
    gather(X, sum, out);
}

// ---------- running ----------

struct Problem {
    int n;
    float *q, *k, *v, *dy;                             // what comes in
    float *y, *dq, *dk, *dv, *top, *total;             // what goes out, and two numbers per row
    float *shares = nullptr, *gradients = nullptr;     // the two tables

    explicit Problem(int n) : n(n) {
        size_t all = (size_t)n * D;
        auto random = [&](int which) {
            std::vector<float> x(all);
            for (size_t i = 0; i < all; i++) x[i] = dense(((unsigned long long)which << 40) + i);
            return on_gpu(x);
        };
        q = random(1), k = random(2), v = random(3), dy = random(4);
        y = on_gpu<float>(all), dq = on_gpu<float>(all), dk = on_gpu<float>(all), dv = on_gpu<float>(all);
        top = on_gpu<float>(n), total = on_gpu<float>(n);
    }
    size_t table_bytes() const { return (size_t)n * n * sizeof(float); }
    void make_tables() { shares = on_gpu<float>((size_t)n * n), gradients = on_gpu<float>((size_t)n * n); }
    ~Problem() { for (float* p : {q, k, v, dy, y, dq, dk, dv, top, total, shares, gradients}) cudaFree(p); }

    int blocks() const { return (n + MINE - 1) / MINE; }
    void stream_forward() { look<<<blocks(), THREADS>>>(q, k, v, y, top, total, n); }
    void stream_backward() {
        back_q<<<blocks(), THREADS>>>(q, k, v, y, dy, top, total, dq, n);
        back_kv<<<blocks(), THREADS>>>(q, k, v, y, dy, top, total, dk, dv, n);
    }
    void table_forward() {
        pairs<<<blocks(), THREADS>>>(q, k, shares, SCALE, n);
        softmax<<<n, THREADS>>>(shares, n);
        weigh<false><<<blocks(), THREADS>>>(shares, v, y, n);
    }
    void table_backward() {
        pairs<<<blocks(), THREADS>>>(dy, v, gradients, 1, n);
        score_gradient<<<n, THREADS>>>(shares, y, dy, gradients, n);
        weigh<false><<<blocks(), THREADS>>>(gradients, k, dq, n);
        weigh<true><<<blocks(), THREADS>>>(gradients, q, dk, n);
        weigh<true><<<blocks(), THREADS>>>(shares, dy, dv, n);
    }
};

// ---------- checks ----------

typedef std::vector<double> Numbers;

// The definition, word for word, in double precision.
Numbers slow(const Numbers& q, const Numbers& k, const Numbers& v, int n) {
    Numbers y(q.size());
    for (int i = 0; i < n; i++) {
        Numbers share(i + 1);
        double most = -INFINITY, sum = 0;
        for (int j = 0; j <= i; j++) {
            for (int d = 0; d < D; d++) share[j] += q[i * D + d] * k[j * D + d] / std::sqrt(double(D));
            most = std::max(most, share[j]);
        }
        for (double& s : share) sum += s = std::exp(s - most);
        for (int j = 0; j <= i; j++) for (int d = 0; d < D; d++) y[i * D + d] += share[j] / sum * v[j * D + d];
    }
    return y;
}

bool close(const std::vector<float>& got, const Numbers& want, double slack) {
    for (size_t i = 0; i < want.size(); i++) if (!(std::abs(got[i] - want[i]) <= slack)) return false;
    return true;
}

// The loss is y . dy. Move one input a little up and a little down, and see how much the loss moves.
// This knows nothing about the formulas of the way back.
void check(Checks& checks, int n) {
    Problem p(n);
    p.make_tables();
    size_t all = (size_t)n * D;
    auto numbers = [&](const float* x) { auto f = from_gpu(x, all); return Numbers(f.begin(), f.end()); };
    Numbers in[3] = {numbers(p.q), numbers(p.k), numbers(p.v)}, dy = numbers(p.dy), y = slow(in[0], in[1], in[2], n);
    auto loss = [&] {
        Numbers y = slow(in[0], in[1], in[2], n);
        double sum = 0;
        for (size_t i = 0; i < all; i++) sum += y[i] * dy[i];
        return sum;
    };
    const int nudges = 200;
    Numbers slope[3];
    for (int which = 0; which < 3; which++) for (int s = 0; s < nudges; s++) {
        double &x = in[which][mix(s + which * 1000) % all], before = x, step = 1e-4;
        x = before + step;
        double up = loss();
        x = before - step;
        slope[which].push_back((up - loss()) / (2 * step));
        x = before;
    }
    for (bool table : {false, true}) {
        std::string name = std::string(table ? "table" : "stream") + " n=" + std::to_string(n);
        table ? p.table_forward() : p.stream_forward();
        table ? p.table_backward() : p.stream_backward();
        OK(cudaGetLastError());
        checks.see(name + " forward", close(from_gpu(p.y, all), y, 1e-5));
        const float* gradients[3] = {p.dq, p.dk, p.dv};
        for (int which = 0; which < 3; which++) {
            auto g = from_gpu(gradients[which], all);
            std::vector<float> got;
            for (int s = 0; s < nudges; s++) got.push_back(g[mix(s + which * 1000) % all]);
            checks.see(name + " gradient of " + "qkv"[which] + " against finite differences", close(got, slope[which], 2e-5));
        }
    }
}

int main(int argc, char** argv) {
    if (!(argc > 2 && has(argc, argv, "measure"))) {
        Checks checks;
        check(checks, 16);
        check(checks, 112);
        return checks.result();
    }
    Report report;
    bool quick = has(argc, argv, "quick");
    const double cap = 10e9; // the two tables together may not take more than this
    for (int n = 256; n <= (quick ? 2048 : 65536); n *= 2) {
        Problem p(n);
        auto time = [&](const char* way, const char* direction, double extra, const std::function<void()>& work) {
            report.add(Row().text("what", "attention").text("way", way).text("direction", direction).num("n", n)
                           .num("extra_bytes", extra).speed(measure(work), (double)n * (n + 1) / 2, "gigapairs_per_s"));
        };
        double kept = 2.0 * n * sizeof(float);
        time("stream", "forward", kept, [&] { p.stream_forward(); });
        time("stream", "backward", kept, [&] { p.stream_backward(); });
        auto y = from_gpu(p.y, (size_t)n * D), dk = from_gpu(p.dk, (size_t)n * D);
        double tables = 2.0 * p.table_bytes();
        if (tables > cap) {
            report.add(Row().text("what", "attention").text("way", "table").num("n", n).num("extra_bytes", tables)
                           .text("not_run", "the two tables are larger than the cap").num("cap_bytes", cap));
            continue;
        }
        p.make_tables();
        time("table", "forward", tables / 2, [&] { p.table_forward(); });
        time("table", "backward", tables, [&] { p.table_backward(); });
        // At these sizes the CPU is too slow to say who is right, but the two ways must agree.
        double apart = 0, size = 0;
        auto y2 = from_gpu(p.y, (size_t)n * D), dk2 = from_gpu(p.dk, (size_t)n * D);
        for (size_t i = 0; i < y.size(); i++) {
            apart = std::max({apart, std::abs(double(y[i]) - y2[i]), std::abs(double(dk[i]) - dk2[i])});
            size = std::max({size, std::abs(double(y[i])), std::abs(double(dk[i]))});
        }
        report.add(Row().text("what", "stream against table").num("n", n).num("largest_difference", apart).num("largest_number", size));
    }
    report.write(argv[2]);
}
