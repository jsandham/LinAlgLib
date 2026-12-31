#include <Vector>
#include <cassert>
#include <iostream>
#include <map>

#include "../../../../include/direct_solvers/tridiagonal/tridiagonal.h"

#include "cuda_tridiagonal_spike_solver_small.h"

#include "tridiagonal_spike_fused_kernels.cuh"
#include "tridiagonal_spike_kernels.cuh"
#include "tridiagonal_spike_one_thread_per_system_kernels.cuh"

#include "../../../trace.h"

namespace linalg
{
    template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, typename T>
    static void launch_transpose(int m, int n, const T* B, T* X)
    {
        ROUTINE_TRACE("launch_transpose");

        static_assert(BLOCKSIZE % BLOCKDIM == 0);
        static_assert(BLOCKSIZE >= BLOCKDIM);

        constexpr int TILE_Y = BLOCKSIZE / BLOCKDIM;
        constexpr int TILE_X = BLOCKDIM;

        const int gridx = (m + TILE_X - 1) / TILE_X;
        const int gridy = (n + TILE_Y - 1) / TILE_Y;

        dim3 threadsPerBlock(TILE_X, TILE_Y);
        dim3 numBlocks(gridx, std::min(gridy, 32768));

        const int ldb = m;
        const int ldx = n;

        transpose_kernel<TILE_X, TILE_Y><<<numBlocks, threadsPerBlock>>>(m, n, ldb, ldx, B, X);
    }

    template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, typename T>
    static void launch_solve_one_thread_per_system(int m,
                                                   int n,
                                                   const T* __restrict__ lower,
                                                   const T* __restrict__ main,
                                                   const T* __restrict__ upper,
                                                   T* __restrict__ rhs)
    {
        ROUTINE_TRACE("launch_solve_one_thread_per_system");

        solve_one_thread_per_system_kernel<BLOCKSIZE, BLOCKDIM>
            <<<(n - 1) / BLOCKSIZE + 1, BLOCKSIZE>>>(m, n, lower, main, upper, rhs);
        CHECK_CUDA_LAUNCH_ERROR();
    }

    template <typename T>
    static void launch_LBMT_solve_mt(int m,
                                     const T* __restrict__ lower,
                                     const T* __restrict__ main,
                                     const T* __restrict__ upper,
                                     T* __restrict__ mt)
    {
        ROUTINE_TRACE("launch_LBMT_solve_mt");

        LBMT_solve_mt_kernel<<<1, 1>>>(m, lower, main, upper, mt);
        CHECK_CUDA_LAUNCH_ERROR();
    }

    template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, typename T>
    static void launch_LBMT_solve_rhs_one_thread_per_system(int m,
                                                            int n,
                                                            const T* __restrict__ lower,
                                                            const T* __restrict__ main,
                                                            const T* __restrict__ upper,
                                                            const T* __restrict__ mt,
                                                            T* __restrict__ rhs)
    {
        ROUTINE_TRACE("launch_LBMT_solve_rhs_one_thread_per_system");

        LBMT_solve_rhs_one_thread_per_system_kernel<BLOCKSIZE, BLOCKDIM>
            <<<(n - 1) / BLOCKSIZE + 1, BLOCKSIZE>>>(m, n, lower, main, upper, mt, rhs);
        CHECK_CUDA_LAUNCH_ERROR();
    }

    template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, typename T>
    static void launch_solve_fused_wvmt(int m,
                                        const T* __restrict__ lower,
                                        const T* __restrict__ main,
                                        const T* __restrict__ upper,
                                        T* __restrict__ coeff1,
                                        T* __restrict__ coeff2,
                                        T* __restrict__ coeff3,
                                        T* __restrict__ coeff4,
                                        T* __restrict__ coeff5,
                                        T* __restrict__ w,
                                        T* __restrict__ v,
                                        T* __restrict__ mt,
                                        int* __restrict__ pivot_mask)
    {
        ROUTINE_TRACE("launch_solve_fused_wvmt");

        solve_fused_wvmt_kernel<BLOCKSIZE, BLOCKDIM><<<BLOCKSIZE / 32, 32>>>(m,
                                                                       lower,
                                                                       main,
                                                                       upper,
                                                                       coeff1,
                                                                       coeff2,
                                                                       coeff3,
                                                                       coeff4,
                                                                       coeff5,
                                                                       w,
                                                                       v,
                                                                       mt,
                                                                       pivot_mask);
        // solve_fused_wvmt_kernel<BLOCKSIZE, BLOCKDIM><<<1, BLOCKSIZE>>>(m,
        //                                                                lower,
        //                                                                main,
        //                                                                upper,
        //                                                                coeff1,
        //                                                                coeff2,
        //                                                                coeff3,
        //                                                                coeff4,
        //                                                                coeff5,
        //                                                                w,
        //                                                                v,
        //                                                                mt,
        //                                                                pivot_mask);
        CHECK_CUDA_LAUNCH_ERROR();
    }

    template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, uint32_t NCOLS, typename T>
    static void launch_solve_rhs_fused(int m,
                                    int n,
                                    const T* __restrict__ coeff1,
                                    const T* __restrict__ coeff2,
                                    const T* __restrict__ coeff3,
                                    const T* __restrict__ coeff4,
                                    const T* __restrict__ coeff5,
                                    const T* __restrict__ w,
                                    const T* __restrict__ v,
                                    const T* __restrict__ mt,
                                    const int* __restrict__ mask,
                                    const T* __restrict__ B,
                                    T* __restrict__ X)
    {
        ROUTINE_TRACE("launch_solve_rhs_fused");

        solve_fused_rhs_kernel<BLOCKSIZE, BLOCKDIM, NCOLS><<<n / NCOLS, BLOCKSIZE>>>(m,
                                                                                  coeff1,
                                                                                  coeff2,
                                                                                  coeff3,
                                                                                  coeff4,
                                                                                  coeff5,
                                                                                  w,
                                                                                  v,
                                                                                  mt,
                                                                                  mask,
                                                                                  B,
                                                                                  X);
        CHECK_CUDA_LAUNCH_ERROR();
    }

    template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, typename T>
    static void tridiagonal_spike_solver_one_thread_per_system(int m,
                                                               int n,
                                                               const T* __restrict__ lower_diag,
                                                               const T* __restrict__ main_diag,
                                                               const T* __restrict__ upper_diag,
                                                               const T* __restrict__ B,
                                                               T* __restrict__ X,
                                                               T* B_pad,
                                                               T* mt)
    {
        ROUTINE_TRACE("tridiagonal_spike_solver_one_thread_per_system");

        // launch_transpose<BLOCKSIZE, BLOCKDIM>(m, n, B, B_pad);
        // launch_solve_one_thread_per_system<BLOCKSIZE, BLOCKDIM>(
        //     m, n, lower_diag, main_diag, upper_diag, B_pad);
        // launch_transpose<BLOCKSIZE, BLOCKDIM>(n, m, B_pad, X);

        launch_transpose<BLOCKSIZE, BLOCKDIM>(m, n, B, B_pad);
        launch_LBMT_solve_mt(m, lower_diag, main_diag, upper_diag, mt);
        launch_LBMT_solve_rhs_one_thread_per_system<BLOCKSIZE, BLOCKDIM>(
            m, n, lower_diag, main_diag, upper_diag, mt, B_pad);
        launch_transpose<BLOCKSIZE, BLOCKDIM>(n, m, B_pad, X);
    }

    template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, typename T>
    static void tridiagonal_spike_solver_fused(int m,
                                                int n,
                                                const T* __restrict__ lower,
                                                const T* __restrict__ main,
                                                const T* __restrict__ upper,
                                                const T* __restrict__ B,
                                                T* __restrict__ X,
                                                T* __restrict__ scratch,
                                                int* __restrict__ mask)
    {
        ROUTINE_TRACE("tridiagonal_spike_solver_fused");

        T* coeff1 = scratch + 0 * BLOCKSIZE * BLOCKDIM;
        T* coeff2 = scratch + 1 * BLOCKSIZE * BLOCKDIM;
        T* coeff3 = scratch + 2 * BLOCKSIZE * BLOCKDIM;
        T* coeff4 = scratch + 3 * BLOCKSIZE * BLOCKDIM;
        T* coeff5 = scratch + 4 * BLOCKSIZE * BLOCKDIM;
        T* w      = scratch + 5 * BLOCKSIZE * BLOCKDIM;
        T* v      = scratch + 6 * BLOCKSIZE * BLOCKDIM;
        T* mt     = scratch + 7 * BLOCKSIZE * BLOCKDIM;

        // constexpr int S_SIZE = 2 * BLOCKSIZE;

        CHECK_CUDA(cudaMemset(w, 0, sizeof(T) * BLOCKSIZE * BLOCKDIM));
        CHECK_CUDA(cudaMemset(v, 0, sizeof(T) * BLOCKSIZE * BLOCKDIM));
        // CHECK_CUDA(cudaMemset(scratch, 0, sizeof(T) * 8 * BLOCKSIZE * BLOCKDIM));

        launch_solve_fused_wvmt<BLOCKSIZE, BLOCKDIM>(m,
                                                     lower,
                                                     main,
                                                     upper,
                                                     coeff1,
                                                     coeff2,
                                                     coeff3,
                                                     coeff4,
                                                     coeff5,
                                                     w,
                                                     v,
                                                     mt,
                                                     mask);

        if(n < 500)
        {
            // For small number of columns we want to launch enough blocks to try and saturate the GPU
            // as much as possible. TODO: We should tune this based on the card being used.
            launch_solve_rhs_fused<BLOCKSIZE, BLOCKDIM, 1>(m,
                                                        n,
                                                        coeff1,
                                                        coeff2,
                                                        coeff3,
                                                        coeff4,
                                                        coeff5,
                                                        w,
                                                        v,
                                                        mt,
                                                        mask,
                                                        B,
                                                        X);
        }
        else
        {
            int remainder = n % 8;
            int nn        = n - remainder;

            launch_solve_rhs_fused<BLOCKSIZE, BLOCKDIM, 8>(m,
                                                        nn,
                                                        coeff1,
                                                        coeff2,
                                                        coeff3,
                                                        coeff4,
                                                        coeff5,
                                                        w,
                                                        v,
                                                        mt,
                                                        mask,
                                                        B,
                                                        X);

            if(remainder > 0)
            {
                launch_solve_rhs_fused<BLOCKSIZE, BLOCKDIM, 1>(m,
                                                            remainder,
                                                            coeff1,
                                                            coeff2,
                                                            coeff3,
                                                            coeff4,
                                                            coeff5,
                                                            w,
                                                            v,
                                                            mt,
                                                            mask,
                                                            B + m * nn,
                                                            X + m * nn);
            }
        }
    }
}

template <typename T>
void linalg::tridiagonal_spike_solver_small(int      m,
                                            int      n,
                                            const T* lower_diag,
                                            const T* main_diag,
                                            const T* upper_diag,
                                            const T* B,
                                            T*       X,
                                            T**      B_pad,
                                            T**      mt_pad,
                                            T**      scratch,
                                            int**    mask,
                                            int      level)
{
    ROUTINE_TRACE("tridiagonal_spike_solver_small");

    using solve_launch_ptr
        = void (*)(int, int, const T*, const T*, const T*, const T*, T*, T*, T*);
    using solve_fused_launch_ptr
        = void (*)(int, int, const T*, const T*, const T*, const T*, T*, T*, int*);

    static const std::map<int, solve_launch_ptr> solve_dispatch = {
        {4, tridiagonal_spike_solver_one_thread_per_system<256, 4>},
        {8, tridiagonal_spike_solver_one_thread_per_system<256, 8>},
        {16, tridiagonal_spike_solver_one_thread_per_system<256, 16>},
        {32, tridiagonal_spike_solver_one_thread_per_system<256, 32>},
        {64, tridiagonal_spike_solver_one_thread_per_system<256, 64>},
    };

    static const std::map<int, solve_fused_launch_ptr> solve_fused_dispatch = {
        {128, tridiagonal_spike_solver_fused<32, 4>},
        {256, tridiagonal_spike_solver_fused<32, 8>},
        {512, tridiagonal_spike_solver_fused<32, 16>},
        {1024, tridiagonal_spike_solver_fused<32, 32>},
        {2048, tridiagonal_spike_solver_fused<64, 32>},
        {4096, tridiagonal_spike_solver_fused<128, 32>},
        {8192, tridiagonal_spike_solver_fused<256, 32>},
    };




    // // test code for debugging
    // {
    //     // 1  0  vt 0  0  0  0  0
    //     // 0  1  vb 0  0  0  0  0
    //     // 0  wt 1  0  vt 0  0  0
    //     // 0  wb 0  1  vb 0  0  0
    //     // 0  0  0  wt 1  0  vt 0
    //     // 0  0  0  wb 0  1  vb 0
    //     // 0  0  0  0  0  wt 1  0
    //     // 0  0  0  0  0  wb 0  1

    //     constexpr int BLOCKSIZE = 8;
    //     constexpr int BLOCKDIM = 8;
    //     constexpr int NCOLS = 1;

    //     int m = BLOCKSIZE * BLOCKDIM;
    //     int n = NCOLS;

    //     // 1  0  2  0  0  0  0  0
    //     // 0  1  2  0  0  0  0  0
    //     // 0  7  1  0  3  0  0  0
    //     // 0  7  0  1  3  0  0  0
    //     // 0  0  0  8  1  0  4  0
    //     // 0  0  0  8  0  1  4  0
    //     // 0  0  0  0  0  9  1  0
    //     // 0  0  0  0  0  9  0  1
    //     std::vector<T> hw(BLOCKSIZE * BLOCKDIM, 0);
    //     std::vector<T> hv(BLOCKSIZE * BLOCKDIM, 0);
    //     std::vector<T> hB(BLOCKSIZE * BLOCKDIM * NCOLS, 1);
    //     std::vector<T> hX(BLOCKSIZE * BLOCKDIM * NCOLS, 0);

    //     for(int i = 0; i < BLOCKDIM; i++)
    //     {
    //         for(int j = 0; j < BLOCKSIZE; j++)
    //         {
    //             int idx = i * BLOCKSIZE + j;
    //             if(j < BLOCKSIZE - 1)
    //             {
    //                 hv[idx] = j + 2;
    //             }
    //             else
    //             {
    //                 hv[idx] = 0;
    //             }

    //             if(j > 0)
    //             {
    //                 hw[idx] = j + 6;
    //             }
    //             else
    //             {
    //                 hw[idx] = 0;
    //             }
    //         }
    //     }

    //     std::cout << "hv" << std::endl;
    //     for(size_t i = 0; i < hv.size(); i++)
    //     {
    //         std::cout << hv[i] << " ";
    //     }
    //     std::cout << "" << std::endl;

    //     std::cout << "hw" << std::endl;
    //     for(size_t i = 0; i < hw.size(); i++)
    //     {
    //         std::cout << hw[i] << " ";
    //     }
    //     std::cout << "" << std::endl;

    //     T* dw = nullptr;
    //     T* dv = nullptr;
    //     T* dB = nullptr;
    //     T* dX = nullptr;
    //     CHECK_CUDA(cudaMalloc((void**)&dw, sizeof(T) * BLOCKSIZE * BLOCKDIM));
    //     CHECK_CUDA(cudaMalloc((void**)&dv, sizeof(T) * BLOCKSIZE * BLOCKDIM));
    //     CHECK_CUDA(cudaMalloc((void**)&dB, sizeof(T) * BLOCKSIZE * BLOCKDIM * NCOLS));
    //     CHECK_CUDA(cudaMalloc((void**)&dX, sizeof(T) * BLOCKSIZE * BLOCKDIM * NCOLS));

    //     CHECK_CUDA(cudaMemcpy(dw, hw.data(), sizeof(T) * BLOCKSIZE * BLOCKDIM, cudaMemcpyHostToDevice));
    //     CHECK_CUDA(cudaMemcpy(dv, hv.data(), sizeof(T) * BLOCKSIZE * BLOCKDIM, cudaMemcpyHostToDevice));
    //     CHECK_CUDA(cudaMemcpy(dB, hB.data(), sizeof(T) * BLOCKSIZE * BLOCKDIM * NCOLS, cudaMemcpyHostToDevice));
    //     CHECK_CUDA(cudaMemcpy(dX, hX.data(), sizeof(T) * BLOCKSIZE * BLOCKDIM * NCOLS, cudaMemcpyHostToDevice));



    //     T* shared_w = nullptr;
    //     T* shared_v = nullptr;
    //     T* shared_rhs = nullptr;
    //     CHECK_CUDA(cudaMalloc((void**)&shared_w, sizeof(T) * 2 *BLOCKSIZE));
    //     CHECK_CUDA(cudaMalloc((void**)&shared_v, sizeof(T) * 2 *BLOCKSIZE));
    //     CHECK_CUDA(cudaMalloc((void**)&shared_rhs, sizeof(T) * 2 *BLOCKSIZE * NCOLS));


    //     reduced_system_solver_kernel<BLOCKSIZE, BLOCKDIM, NCOLS><<<1, BLOCKSIZE>>>(m,
    //         dw,
    //         dv,
    //         dB,
    //         dX,
    //         shared_w,
    //         shared_v,
    //         shared_rhs);
    //     CHECK_CUDA_LAUNCH_ERROR();

    //     std::vector<T> hshared_w(2 * BLOCKSIZE, 0);
    //     std::vector<T> hshared_v(2 * BLOCKSIZE, 0);
    //     std::vector<T> hshared_rhs(2 * BLOCKSIZE * NCOLS, 0);

    //     CHECK_CUDA(cudaMemcpy(hshared_w.data(), shared_w, sizeof(T) * 2 * BLOCKSIZE, cudaMemcpyDeviceToHost));
    //     CHECK_CUDA(cudaMemcpy(hshared_v.data(), shared_v, sizeof(T) * 2 * BLOCKSIZE, cudaMemcpyDeviceToHost));
    //     CHECK_CUDA(cudaMemcpy(hshared_rhs.data(), shared_rhs, sizeof(T) * 2 * BLOCKSIZE * NCOLS, cudaMemcpyDeviceToHost));

    //     std::cout << "hshared_v" << std::endl;
    //     for(size_t i = 0; i < hshared_v.size(); i++)
    //     {
    //         std::cout << hshared_v[i] << " ";
    //     }
    //     std::cout << "" << std::endl;

    //     std::cout << "hshared_w" << std::endl;
    //     for(size_t i = 0; i < hshared_w.size(); i++)
    //     {
    //         std::cout << hshared_w[i] << " ";
    //     }
    //     std::cout << "" << std::endl;

    //     std::cout << "hshared_rhs" << std::endl;
    //     for(size_t i = 0; i < hshared_rhs.size(); i++)
    //     {
    //         std::cout << hshared_rhs[i] << " ";
    //     }
    //     std::cout << "" << std::endl;


    //     CHECK_CUDA(cudaMemcpy(hX.data(), dX, sizeof(T) * BLOCKSIZE * BLOCKDIM, cudaMemcpyDeviceToHost));

    //     std::cout << "hX" << std::endl;
    //     for(size_t i = 0; i < hX.size(); i++)
    //     {
    //         std::cout << hX[i] << " ";
    //     }
    //     std::cout << "" << std::endl;

    //     std::vector<T> hsolution(2 * BLOCKSIZE, 0);

    //     for(int i = 0; i < BLOCKSIZE; i++)
    //     {
    //         hsolution[2 * i + 0] = hX[i * BLOCKDIM + 0];
    //         hsolution[2 * i + 1] = hX[i * BLOCKDIM + BLOCKDIM - 1];
    //     }

    //     std::cout << "hsolution" << std::endl;
    //     for(size_t i = 0; i < hsolution.size(); i++)
    //     {
    //         std::cout << hsolution[i] << " ";
    //     }
    //     std::cout << "" << std::endl;

    //     // Write matrix we are looking to solve as a dense matrix in row order
    //     // 1  0  2  0  0  0  0  0
    //     // 0  1  2  0  0  0  0  0
    //     // 0  7  1  0  3  0  0  0
    //     // 0  7  0  1  3  0  0  0
    //     // 0  0  0  8  1  0  4  0
    //     // 0  0  0  8  0  1  4  0
    //     // 0  0  0  0  0  9  1  0
    //     // 0  0  0  0  0  9  0  1
    //     // std::vector<T> hA = {1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    //     //                     0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    //     //                     0.0, 7.0, 1.0, 0.0, 3.0, 0.0, 0.0, 0.0,
    //     //                     0.0, 7.0, 0.0, 1.0, 3.0, 0.0, 0.0, 0.0,
    //     //                     0.0, 0.0, 0.0, 8.0, 1.0, 0.0, 4.0, 0.0,
    //     //                     0.0, 0.0, 0.0, 8.0, 0.0, 1.0, 4.0, 0.0,
    //     //                     0.0, 0.0, 0.0, 0.0, 0.0, 9.0, 1.0, 0.0,
    //     //                     0.0, 0.0, 0.0, 0.0, 0.0, 9.0, 0.0, 1.0};
    //     std::vector<T> hA = {1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    //                          0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    //                          0.0, 7.0, 1.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    //                          0.0, 7.0, 0.0, 1.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    //                          0.0, 0.0, 0.0, 8.0, 1.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    //                          0.0, 0.0, 0.0, 8.0, 0.0, 1.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    //                          0.0, 0.0, 0.0, 0.0, 0.0, 9.0, 1.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    //                          0.0, 0.0, 0.0, 0.0, 0.0, 9.0, 0.0, 1.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    //                          0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 1.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    //                          0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 1.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    //                          0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 11.0, 1.0, 0.0, 7.0, 0.0, 0.0, 0.0,
    //                          0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 11.0, 0.0, 1.0, 7.0, 0.0, 0.0, 0.0,
    //                          0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 12.0, 1.0, 0.0, 8.0, 0.0,
    //                          0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 12.0, 0.0, 1.0, 8.0, 0.0,
    //                          0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 13.0, 1.0, 0.0,
    //                          0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 13.0, 0.0, 1.0};
    //     // Compute matrix product with solution vector to verify that we get the correct result
    //     std::vector<T> hresult(2 * BLOCKSIZE, 0);
    //     for(int i = 0; i < 2 * BLOCKSIZE; i++)
    //     {
    //         for(int j = 0; j < 2 * BLOCKSIZE; j++)
    //         {
    //             hresult[i] += hA[i * 2 * BLOCKSIZE + j] * hsolution[j];
    //         }
    //     }

    //     std::cout << "hresult" << std::endl;
    //     for(size_t i = 0; i < hresult.size(); i++)
    //     {
    //         std::cout << hresult[i] << " ";
    //     }
    //     std::cout << "" << std::endl;

    //     CHECK_CUDA(cudaFree(dw));
    //     CHECK_CUDA(cudaFree(dv));
    //     CHECK_CUDA(cudaFree(dB));
    //     CHECK_CUDA(cudaFree(dX));
    // }









    if(m <= 64)
    {
        auto dispatch_it = solve_dispatch.lower_bound(m);
        if(dispatch_it != solve_dispatch.end())
        {
            dispatch_it->second(
                m, n, lower_diag, main_diag, upper_diag, B, X, B_pad[level], mt_pad[level]);
        }
        else
        {
            std::cout << "Error: Dispath for problem size <= 64 failed." << std::endl;
            return;
        }
    }
    else
    {
        auto dispatch_it = solve_fused_dispatch.lower_bound(m);
        if(dispatch_it != solve_fused_dispatch.end())
        {
            dispatch_it->second(
                m, n, lower_diag, main_diag, upper_diag, B, X, scratch[level], mask[level]);
        }
        else
        {
            std::cout << "Error: Dispath for problem size <= 8192 failed." << std::endl;
            return;
        }
    }
}

// Explicit instantiations
template void linalg::tridiagonal_spike_solver_small<double>(int,
                                                             int,
                                                             const double*,
                                                             const double*,
                                                             const double*,
                                                             const double*,
                                                             double*,
                                                             double**,
                                                             double**,
                                                             double**,
                                                             int**,
                                                             int);
template void linalg::tridiagonal_spike_solver_small<float>(int,
                                                            int,
                                                            const float*,
                                                            const float*,
                                                            const float*,
                                                            const float*,
                                                            float*,
                                                            float**,
                                                            float**,
                                                            float**,
                                                            int**,
                                                            int);
