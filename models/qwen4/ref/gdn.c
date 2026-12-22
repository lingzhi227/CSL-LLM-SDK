// The gated delta rule over T positions, V heads, d x d states (f32), the published order of operations per position:
//   S *= decay;  p = k S;  delta = (v - p) beta;  S += k (x) delta;  o = q S
// gcc -O3 -march=native -fopenmp -ffast-math -shared -fPIC
void gdn(long T, int V, int d, const float *restrict q, const float *restrict k, const float *restrict v, const float *restrict decay, const float *restrict beta, float *restrict S, float *restrict o) {
#pragma omp parallel for schedule(static)
    for (int h = 0; h < V; h++) {
        float *restrict s = S + (long)h * d * d;
        float p[d];
        for (long t = 0; t < T; t++) {
            const float *qt = q + (t * V + h) * d, *kt = k + (t * V + h) * d, *vt = v + (t * V + h) * d;
            float *ot = o + (t * V + h) * d, g = decay[t * V + h], b = beta[t * V + h];
            for (int j = 0; j < d; j++) p[j] = 0;
            for (int i = 0; i < d; i++) { float *r = s + (long)i * d, a = kt[i]; for (int j = 0; j < d; j++) { r[j] *= g; p[j] += a * r[j]; } }
            for (int j = 0; j < d; j++) { p[j] = (vt[j] - p[j]) * b; ot[j] = 0; }
            for (int i = 0; i < d; i++) { float *r = s + (long)i * d, a = kt[i], c = qt[i]; for (int j = 0; j < d; j++) { r[j] += a * p[j]; ot[j] += c * r[j]; } }
        }
    }
}
