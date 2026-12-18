#include <iostream>
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mpi.h>
#include <omp.h>

using namespace std;

const double A1 = -1.0;
const double B1 =  2.0;
const double A2 =  0.0;
const double B2 =  3.0;

int M_GLOBAL = 20;
int N_GLOBAL = 20;
double h1, h2;
double eps;
const double delta = 1e-6;

int rank_mpi, size_mpi;

double cross(double x1, double y1, double x2, double y2, double px, double py)
{
    return (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1);
}

bool in_D(double x, double y)
{
    double c1 = cross(-1.0, 0.0, 2.0, 0.0, x, y);
    double c2 = cross(2.0, 0.0, 0.0, 3.0, x, y);
    double c3 = cross(0.0, 3.0, -1.0, 0.0, x, y);
    return (c1 >= -1e-12) && (c2 >= -1e-12) && (c3 >= -1e-12);
}

double compute_Sij(int i_global, int j)
{
    double x_half_left  = A1 + (i_global - 0.5) * h1;
    double x_half_right = A1 + (i_global + 0.5) * h1;
    double y_half_bot   = A2 + (j - 0.5) * h2;
    double y_half_top   = A2 + (j + 0.5) * h2;

    int count = 0;
    if (in_D(x_half_left,  y_half_bot))  count++;
    if (in_D(x_half_right, y_half_bot))  count++;
    if (in_D(x_half_left,  y_half_top))  count++;
    if (in_D(x_half_right, y_half_top))  count++;

    double xc = 0.5 * (x_half_left + x_half_right);
    double yc = 0.5 * (y_half_bot + y_half_top);
    if (in_D(xc, yc)) count++;

    return (static_cast<double>(count) / 5.0) * h1 * h2;
}

void exchange_halo(vector<vector<double> >& w, int local_M)
{
    MPI_Status st;
    if (rank_mpi > 0)
    {
        MPI_Sendrecv(w[1].data(), N_GLOBAL + 1, MPI_DOUBLE, rank_mpi - 1, 0,
                     w[0].data(), N_GLOBAL + 1, MPI_DOUBLE, rank_mpi - 1, 1,
                     MPI_COMM_WORLD, &st);
    }
    if (rank_mpi < size_mpi - 1)
    {
        MPI_Sendrecv(w[local_M].data(), N_GLOBAL + 1, MPI_DOUBLE, rank_mpi + 1, 1,
                     w[local_M + 1].data(), N_GLOBAL + 1, MPI_DOUBLE, rank_mpi + 1, 0,
                     MPI_COMM_WORLD, &st);
    }
}

void apply_A(const vector<vector<double> >& w,
             const vector<vector<double> >& Q,
             vector<vector<double> >& Aw,
             int local_M)
{
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 1; i <= local_M; ++i)
    {
        for (int j = 1; j < N_GLOBAL; ++j)
        {
            double lapl = (w[i-1][j] - 2.0*w[i][j] + w[i+1][j]) / (h1*h1)
                        + (w[i][j-1] - 2.0*w[i][j] + w[i][j+1]) / (h2*h2);
            Aw[i][j] = -lapl + Q[i][j] * w[i][j];
        }
    }
}

void precond_solve(const vector<vector<double> >& r,
                   const vector<vector<double> >& Q,
                   vector<vector<double> >& z,
                   int local_M)
{
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 1; i <= local_M; ++i)
    {
        for (int j = 1; j < N_GLOBAL; ++j)
        {
            double Dij = 2.0/(h1*h1) + 2.0/(h2*h2) + Q[i][j];
            z[i][j] = r[i][j] / Dij;
        }
    }
}

double scalar_product(const vector<vector<double> >& u,
                      const vector<vector<double> >& v,
                      int local_M)
{
    double local_res = 0.0;
    #pragma omp parallel for collapse(2) reduction(+:local_res) schedule(static)
    for (int i = 1; i <= local_M; ++i)
    {
        for (int j = 1; j < N_GLOBAL; ++j)
        {
            local_res += h1 * h2 * u[i][j] * v[i][j];
        }
    }
    double global_res;
    MPI_Allreduce(&local_res, &global_res, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return global_res;
}

int cg_solve(vector<vector<double> >& w0,
             const vector<vector<double> >& Q,
             const vector<vector<double> >& B,
             int local_M)
{
    int iter = 0;
    vector<vector<double> > r(local_M + 2, vector<double>(N_GLOBAL + 1, 0.0));
    vector<vector<double> > z(local_M + 2, vector<double>(N_GLOBAL + 1, 0.0));
    vector<vector<double> > p(local_M + 2, vector<double>(N_GLOBAL + 1, 0.0));
    vector<vector<double> > Aw(local_M + 2, vector<double>(N_GLOBAL + 1, 0.0));
    vector<vector<double> > w_old = w0;

    exchange_halo(w0, local_M);
    apply_A(w0, Q, Aw, local_M);

    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 1; i <= local_M; ++i)
        for (int j = 1; j < N_GLOBAL; ++j)
            r[i][j] = B[i][j] - Aw[i][j];

    precond_solve(r, Q, z, local_M);
    p = z;
    double rz_old = scalar_product(z, r, local_M);

    for (;;)
    {
        iter++;
        exchange_halo(p, local_M);
        apply_A(p, Q, Aw, local_M);

        double Ap_p = scalar_product(Aw, p, local_M);
        double alpha = rz_old / Ap_p;

        #pragma omp parallel for collapse(2) schedule(static)
        for (int i = 1; i <= local_M; ++i)
            for (int j = 1; j < N_GLOBAL; ++j)
                w0[i][j] += alpha * p[i][j];

        double local_norm2 = 0.0;
        #pragma omp parallel for collapse(2) reduction(+:local_norm2) schedule(static)
        for (int i = 1; i <= local_M; ++i)
        {
            for (int j = 1; j < N_GLOBAL; ++j)
            {
                double d = w0[i][j] - w_old[i][j];
                local_norm2 += h1 * h2 * d * d;
            }
        }
        double global_norm2;
        MPI_Allreduce(&local_norm2, &global_norm2, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        if (sqrt(global_norm2) < delta)
            break;

        #pragma omp parallel for collapse(2) schedule(static)
        for (int i = 1; i <= local_M; ++i)
            for (int j = 1; j < N_GLOBAL; ++j)
                r[i][j] -= alpha * Aw[i][j];

        #pragma omp parallel for collapse(2) schedule(static)
        for (int i = 1; i <= local_M; ++i)
            for (int j = 1; j < N_GLOBAL; ++j)
                w_old[i][j] = w0[i][j];

        precond_solve(r, Q, z, local_M);
        double rz_new = scalar_product(z, r, local_M);
        double beta = rz_new / rz_old;

        #pragma omp parallel for collapse(2) schedule(static)
        for (int i = 1; i <= local_M; ++i)
            for (int j = 1; j < N_GLOBAL; ++j)
                p[i][j] = z[i][j] + beta * p[i][j];

        rz_old = rz_new;
    }
    return iter;
}

int main(int argc, char** argv)
{
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank_mpi);
    MPI_Comm_size(MPI_COMM_WORLD, &size_mpi);

    if (argc >= 3)
    {
        M_GLOBAL = atoi(argv[1]);
        N_GLOBAL = atoi(argv[2]);
    }

    h1 = (B1 - A1) / M_GLOBAL;
    h2 = (B2 - A2) / N_GLOBAL;
    eps = max(h1, h2) * max(h1, h2);

    int total_inner = M_GLOBAL - 1;
    int local_rows = total_inner / size_mpi;
    int rem = total_inner % size_mpi;

    int start_i = (rank_mpi < rem) ? (rank_mpi * (local_rows + 1) + 1)
                                   : (rank_mpi * local_rows + rem + 1);
    int local_M = (rank_mpi < rem) ? (local_rows + 1) : local_rows;

    vector<vector<double> > Q(local_M + 2, vector<double>(N_GLOBAL + 1, 0.0));
    vector<vector<double> > B(local_M + 2, vector<double>(N_GLOBAL + 1, 0.0));
    vector<vector<double> > w(local_M + 2, vector<double>(N_GLOBAL + 1, 0.0));

    for (int i = 0; i <= local_M + 1; ++i)
    {
        int i_global = start_i + i - 1;
        double x = A1 + i_global * h1;
        w[i][0] = sin(x + A2);
        w[i][N_GLOBAL] = sin(x + B2);
    }
    if (rank_mpi == 0)
    {
        for (int j = 0; j <= N_GLOBAL; ++j)
            w[0][j] = sin(A1 + A2 + j * h2);
    }
    if (rank_mpi == size_mpi - 1)
    {
        for (int j = 0; j <= N_GLOBAL; ++j)
            w[local_M + 1][j] = sin(B1 + A2 + j * h2);
    }

    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 1; i <= local_M; ++i)
    {
        for (int j = 1; j < N_GLOBAL; ++j)
        {
            int i_global = start_i + i - 1;
            double xc = A1 + i_global * h1;
            double yc = A2 + j * h2;
            double S = compute_Sij(i_global, j);
            Q[i][j] = (h1*h2 - S) / (h1 * h2 * eps);
            double Fij = in_D(xc, yc) ? 1.0 : 0.0;
            B[i][j] = Fij + Q[i][j] * sin(xc + yc);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();
    int iter_num = cg_solve(w, Q, B, local_M);
    double t_end   = MPI_Wtime();
    double time_sec = t_end - t_start;

    if (rank_mpi == 0)
    {
        int num_threads = 1;
        #pragma omp parallel
        {
            #pragma omp master
            num_threads = omp_get_num_threads();
        }
        printf("M=%d N=%d procs=%d threads=%d iterations=%d time_sec=%.5lf\n",
               M_GLOBAL, N_GLOBAL, size_mpi, num_threads, iter_num, time_sec);
    }

    MPI_Finalize();
    return 0;
}