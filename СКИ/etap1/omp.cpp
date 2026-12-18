#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <omp.h>
#include <cstdlib>   // для atoi

using namespace std;

// ===================== Вариант 1 Треугольник A(-1,0), B(2,0), C(0,3) =====================
const double A1 = -1.0;
const double B1 =  2.0;
const double A2 =  0.0;
const double B2 =  3.0;

int M = 20;
int N = 20;

double h1, h2;
double eps;
const double delta = 1e-6;

double cross(double x1,double y1,double x2,double y2,double px,double py)
{
    return (x2-x1)*(py-y1) - (y2-y1)*(px-x1);
}

bool in_D(double x, double y)
{
    double c1 = cross(-1.0,0.0, 2.0,0.0, x,y);
    double c2 = cross(2.0,0.0, 0.0,3.0, x,y);
    double c3 = cross(0.0,3.0,-1.0,0.0, x,y);

    bool ok1 = c1 >= -1e-12;
    bool ok2 = c2 >= -1e-12;
    bool ok3 = c3 >= -1e-12;
    return ok1 && ok2 && ok3;
}

double compute_Sij(int i, int j)
{
    double x_half_left  = A1 + (i - 0.5)*h1;
    double x_half_right = A1 + (i + 0.5)*h1;
    double y_half_bot   = A2 + (j - 0.5)*h2;
    double y_half_top   = A2 + (j + 0.5)*h2;

    int count = 0;
    if(in_D(x_half_left,  y_half_bot))  count++;
    if(in_D(x_half_right, y_half_bot))  count++;
    if(in_D(x_half_left,  y_half_top))  count++;
    if(in_D(x_half_right, y_half_top))  count++;
    double xc = 0.5*(x_half_left + x_half_right);
    double yc = 0.5*(y_half_bot + y_half_top);
    if(in_D(xc, yc)) count++;

    double S = (static_cast<double>(count)/5.0) * h1 * h2;
    return S;
}

double scalar_product(const vector<vector<double> >& u, const vector<vector<double> >& v)
{
    double res = 0.0;
    #pragma omp parallel for collapse(2) reduction(+:res)
    for(int i = 1; i < M; ++i)
    {
        for(int j = 1; j < N; ++j)
        {
            res += h1 * h2 * u[i][j] * v[i][j];
        }
    }
    return res;
}

void apply_A(const vector<vector<double> >& w,
             const vector<vector<double> >& Q,
             vector<vector<double> >& Aw)
{
    #pragma omp parallel for collapse(2)
    for(int i = 1; i < M; ++i)
    {
        for(int j = 1; j < N; ++j)
        {
            double lapl = (w[i-1][j] - 2.0*w[i][j] + w[i+1][j])/(h1*h1)
                        + (w[i][j-1] - 2.0*w[i][j] + w[i][j+1])/(h2*h2);
            Aw[i][j] = -lapl + Q[i][j] * w[i][j];
        }
    }
}

void precond_solve(const vector<vector<double> >& r,
                   const vector<vector<double> >& Q,
                   vector<vector<double> >& z)
{
    #pragma omp parallel for collapse(2)
    for(int i = 1; i < M; ++i)
    {
        for(int j = 1; j < N; ++j)
        {
            double Dij = 2.0/(h1*h1) + 2.0/(h2*h2) + Q[i][j];
            z[i][j] = r[i][j] / Dij;
        }
    }
}

int cg_solve(vector<vector<double> >& w0,
             const vector<vector<double> >& Q,
             const vector<vector<double> >& B)
{
    int iter = 0;
    vector<vector<double> > r(M+1, vector<double >(N+1, 0.0));
    vector<vector<double> > z(M+1, vector<double >(N+1, 0.0));
    vector<vector<double> > p(M+1, vector<double >(N+1, 0.0));
    vector<vector<double> > Aw(M+1, vector<double >(N+1, 0.0));
    vector<vector<double> > w_old = w0;

    apply_A(w0, Q, Aw);
    #pragma omp parallel for collapse(2)
    for(int i = 1; i < M; ++i)
        for(int j = 1; j < N; ++j)
            r[i][j] = B[i][j] - Aw[i][j];

    precond_solve(r, Q, z);
    p = z;
    double rz_old = scalar_product(z, r);

    for(;;)
    {
        iter++;
        apply_A(p, Q, Aw);
        double Ap_p = scalar_product(Aw, p);
        double alpha = rz_old / Ap_p;

        #pragma omp parallel for collapse(2)
        for(int i = 1; i < M; ++i)
            for(int j = 1; j < N; ++j)
                w0[i][j] += alpha * p[i][j];

        double norm_diff = 0.0;
        #pragma omp parallel for collapse(2) reduction(+:norm_diff)
        for(int i = 1; i < M; ++i)
        {
            for(int j = 1; j < N; ++j)
            {
                double d = w0[i][j] - w_old[i][j];
                norm_diff += h1 * h2 * d * d;
            }
        }
        norm_diff = sqrt(norm_diff);
        if(norm_diff < delta)
            break;

        #pragma omp parallel for collapse(2)
        for(int i = 1; i < M; ++i)
            for(int j = 1; j < N; ++j)
                r[i][j] -= alpha * Aw[i][j];

        w_old = w0;
        precond_solve(r, Q, z);
        double rz_new = scalar_product(z, r);
        double beta = rz_new / rz_old;

        #pragma omp parallel for collapse(2)
        for(int i = 1; i < M; ++i)
            for(int j = 1; j < N; ++j)
                p[i][j] = z[i][j] + beta * p[i][j];

        rz_old = rz_new;
    }
    return iter;
}

int main(int argc, char** argv)
{
    if(argc >=3)
    {
        M = atoi(argv[1]);
        N = atoi(argv[2]);
    }
    int omp_threads = omp_get_max_threads();
    cout << "OMP_MAX_THREADS(default): " << omp_threads << endl;

    h1 = (B1 - A1)/M;
    h2 = (B2 - A2)/N;
    eps = max(h1, h2) * max(h1, h2);

    vector<vector<double> > Q(M+1, vector<double >(N+1, 0.0));
    vector<vector<double> > B(M+1, vector<double >(N+1, 0.0));
    vector<vector<double> > w(M+1, vector<double >(N+1, 0.0));

    for(int i = 0; i <= M; ++i)
    {
        double x = A1 + i*h1;
        w[i][0]  = sin(x + A2);
        w[i][N]  = sin(x + B2);
    }
    for(int j = 0; j <= N; ++j)
    {
        double y = A2 + j*h2;
        w[0][j]  = sin(A1 + y);
        w[M][j]  = sin(B1 + y);
    }

    #pragma omp parallel for collapse(2)
    for(int i = 1; i < M; ++i)
    {
        for(int j = 1; j < N; ++j)
        {
            double S = compute_Sij(i,j);
            Q[i][j] = (h1*h2 - S) / (h1 * h2 * eps);

            double xc = A1 + i*h1;
            double yc = A2 + j*h2;
            double Fij = in_D(xc, yc) ? 1.0 : 0.0;
            B[i][j] = Fij + Q[i][j] * sin(xc + yc);
        }
    }

    auto t_start = chrono::high_resolution_clock::now();
    int iter_num = cg_solve(w, Q, B);
    auto t_end   = chrono::high_resolution_clock::now();
    double time_sec = chrono::duration<double>(t_end - t_start).count();

    cout << "M=" << M << " N=" << N
         << " iterations=" << iter_num
         << " time_sec=" << time_sec << endl;

    FILE* fout = fopen("solution_omp.txt","w");
    for(int i = 0; i <= M; ++i)
    {
        for(int j = 0; j <= N; ++j)
        {
            double x = A1 + i*h1;
            double y = A2 + j*h2;
            fprintf(fout, "%.8lf %.8lf %.8lf\n", x, y, w[i][j]);
        }
    }
    fclose(fout);

    return 0;
}
