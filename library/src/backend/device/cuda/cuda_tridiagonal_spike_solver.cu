#include <Vector>
#include <cassert>
#include <iostream>
#include <map>

#include "../../../../include/direct_solvers/tridiagonal/tridiagonal.h"

#include "cuda_tridiagonal_spike_solver.h"
#include "cuda_tridiagonal_spike_solver_small.h"

#include "tridiagonal_spike_kernels.cuh"

#include "../../../trace.h"

namespace linalg
{
    template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, typename T>
    static void launch_data_marshaling_new(int      m,
                                       int      m_pad,
                                       const T* lower,
                                       const T* main,
                                       const T* upper,
                                       T*       lower_pad,
                                       T*       main_pad,
                                       T*       upper_pad)
    {
        ROUTINE_TRACE("launch_data_marshaling_new");

        dim3 grid((m_pad - 1) / (BLOCKSIZE * BLOCKDIM) + 1, 1, 1);
        dim3 block(BLOCKSIZE, 1, 1);

        data_marshaling_new_kernel<BLOCKSIZE, BLOCKDIM><<<grid, block>>>(
            m, m_pad, lower, main, upper, lower_pad, main_pad, upper_pad);
        CHECK_CUDA_LAUNCH_ERROR();
    }

    template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, typename T>
    static void launch_reverse_data_marshaling_new(int      m,
                                       int      m_pad,
                                       const T* lower_pad,
                                       const T* main_pad,
                                       const T* upper_pad,
                                       T*       lower,
                                       T*       main,
                                       T*       upper)
    {
        ROUTINE_TRACE("launch_reverse_data_marshaling_new");

        dim3 grid((m_pad - 1) / (BLOCKSIZE * BLOCKDIM) + 1, 1, 1);
        dim3 block(BLOCKSIZE, 1, 1);

        reverse_data_marshaling_new_kernel<BLOCKSIZE, BLOCKDIM><<<grid, block>>>(
            m, m_pad, lower_pad, main_pad, upper_pad, lower, main, upper);
        CHECK_CUDA_LAUNCH_ERROR();
    }

    template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, uint32_t NCOLS, typename T>
    static void launch_data_marshaling_B_new(int      m,
                                       int      m_pad,
                                       int n,
                                       const T* B,
                                       T*       B_pad)
    {
        ROUTINE_TRACE("launch_data_marshaling_B_new");

        dim3 grid((m_pad - 1) / (BLOCKSIZE * BLOCKDIM) + 1, (n - 1) / NCOLS + 1, 1);
        dim3 block(BLOCKSIZE, 1, 1);

        data_marshaling_B_new_kernel<BLOCKSIZE, BLOCKDIM, NCOLS><<<grid, block>>>(
            m, m_pad, n, B, B_pad);
        CHECK_CUDA_LAUNCH_ERROR();
    }

    template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, uint32_t NCOLS, typename T>
    static void launch_reverse_data_marshaling_B_new(int      m,
                                       int      m_pad,
                                       int n,
                                       const T* B_pad,
                                       T*       B)
    {
        ROUTINE_TRACE("launch_reverse_data_marshaling_B_new");

        dim3 grid((m_pad - 1) / (BLOCKSIZE * BLOCKDIM) + 1, (n - 1) / NCOLS + 1, 1);
        dim3 block(BLOCKSIZE, 1, 1);

        reverse_data_marshaling_B_new_kernel<BLOCKSIZE, BLOCKDIM, NCOLS><<<grid, block>>>(
            m, m_pad, n, B_pad, B);
        CHECK_CUDA_LAUNCH_ERROR();









        // const int grid_x = ((m_pad / BLOCKDIM) - 1) / BLOCKSIZE + 1;
        // const int grid_y = std::min(static_cast<int>((n - 1) / NCOLS + 1), 32768);

        // const dim3 grid(grid_x, grid_y, 1);
        // const dim3 block(BLOCKSIZE, 1, 1);

        // LBMT_solve_rhs_kernel<BLOCKSIZE, BLOCKDIM, NCOLS>
        //     <<<grid, block>>>(
        //         m_pad, n, lower_pad, main_pad, upper_pad, mt_pad, B_pad);
        // CHECK_CUDA_LAUNCH_ERROR();
    }





























    // template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, typename T>
    // static void launch_LBMT_solve(int      m_pad,
    //                               int      n,
    //                               const T* lower,
    //                               const T* main,
    //                               const T* upper,
    //                               T*       w_pad,
    //                               T*       v_pad,
    //                               T*       mt_pad,
    //                               T*       B_pad)
    // {
    //     ROUTINE_TRACE("launch_LBMT_solve");

    //     const int grid = ((m_pad / BLOCKDIM) - 1) / BLOCKSIZE + 1;

    //     LBMT_solve_kernel<BLOCKSIZE, BLOCKDIM><<<dim3(grid, 1, 1), dim3(BLOCKSIZE, 1, 1)>>>(
    //         m_pad, 1, lower, main, upper, w_pad, v_pad, mt_pad, B_pad);
    //     CHECK_CUDA_LAUNCH_ERROR();
    // }

    template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, typename T>
    static void launch_LBMT_solve_wvmt(
        int m_pad, T* lower_pad, T* main_pad, T* upper_pad, T* w_pad, T* v_pad, T* mt_pad)
    {
        ROUTINE_TRACE("launch_LBMT_solve_wvmt");

        const int grid = ((m_pad / BLOCKDIM) - 1) / BLOCKSIZE + 1;

        LBMT_solve_wvmt_kernel<BLOCKSIZE, BLOCKDIM><<<dim3(grid, 1, 1), dim3(BLOCKSIZE, 1, 1)>>>(
            m_pad, lower_pad, main_pad, upper_pad, w_pad, v_pad, mt_pad);
        CHECK_CUDA_LAUNCH_ERROR();
    }

    template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, uint32_t NCOLS, typename T>
    static void launch_LBMT_solve_rhs(int      m_pad,
                                      int      n,
                                      const T* lower_pad,
                                      const T* main_pad,
                                      const T* upper_pad,
                                      const T* mt_pad,
                                      T*       B_pad)
    {
        ROUTINE_TRACE("launch_LBMT_solve_rhs");

        const int grid_x = ((m_pad / BLOCKDIM) - 1) / BLOCKSIZE + 1;
        const int grid_y = std::min(static_cast<int>((n - 1) / NCOLS + 1), 32768);

        const dim3 grid(grid_x, grid_y, 1);
        const dim3 block(BLOCKSIZE, 1, 1);

        LBMT_solve_rhs_kernel<BLOCKSIZE, BLOCKDIM, NCOLS>
            <<<grid, block>>>(
                m_pad, n, lower_pad, main_pad, upper_pad, mt_pad, B_pad);
        CHECK_CUDA_LAUNCH_ERROR();
    }

    template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, uint32_t NCOLS, typename T>
    static void launch_fill_s_matrix(int      m_pad,
                                     int      n,
                                     const T* w,
                                     const T* v,
                                     const T* B_pad,
                                     T*       S_lower,
                                     T*       S_main,
                                     T*       S_upper,
                                     T*       S_B)
    {
        ROUTINE_TRACE("launch_fill_s_matrix");

        const int grid_x = ((m_pad / BLOCKDIM) - 1) / BLOCKSIZE + 1;
        const int grid_y = std::min(static_cast<int>((n - 1) / NCOLS + 1), 32768);

        const dim3 grid(grid_x, grid_y, 1);
        const dim3 block(BLOCKSIZE, 1, 1);

        fill_s_matrix_kernel<BLOCKSIZE, BLOCKDIM, NCOLS>
            <<<grid, block>>>(
                m_pad, n, w, v, B_pad, S_lower, S_main, S_upper, S_B);
        CHECK_CUDA_LAUNCH_ERROR();
    }

    template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, uint32_t NCOLS, typename T>
    static void launch_scatter_S_B_to_B_pad(int m_pad, int n, const T* S_B, T* B_pad)
    {
        ROUTINE_TRACE("launch_scatter_S_B_to_B_pad");

        const int grid_x = ((m_pad / BLOCKDIM) - 1) / BLOCKSIZE + 1;
        const int grid_y = std::min(static_cast<int>((n - 1) / NCOLS + 1), 32768);

        const dim3 grid(grid_x, grid_y, 1);
        const dim3 block(BLOCKSIZE, 1, 1);

        scatter_S_B_to_B_pad_kernel<BLOCKSIZE, BLOCKDIM, NCOLS>
            <<<grid, block>>>(m_pad, n, S_B, B_pad);
        CHECK_CUDA_LAUNCH_ERROR();
    }

    template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, uint32_t NCOLS, typename T>
    static void launch_backward_solve(int m_pad, int n, const T* w_pad, const T* v_pad, T* B_pad)
    {
        ROUTINE_TRACE("launch_backward_solve");

        const int grid_x = ((m_pad / BLOCKDIM) - 1) / BLOCKSIZE + 1;
        const int grid_y = std::min(static_cast<int>((n - 1) / NCOLS + 1), 32768);

        const dim3 grid(grid_x, grid_y, 1);
        const dim3 block(BLOCKSIZE, 1, 1);

        backward_solve_kernel<BLOCKSIZE, BLOCKDIM, NCOLS>
            <<<grid, block>>>(m_pad, n, w_pad, v_pad, B_pad);
        CHECK_CUDA_LAUNCH_ERROR();

        // const int grid = (m_pad - 1) / BLOCKSIZE + 1;
        // backward_solve_kernel<BLOCKSIZE, BLOCKDIM>
        //     <<<dim3(grid, std::min(n, 32768), 1), dim3(BLOCKSIZE, 1, 1)>>>(
        //         m_pad, n, w_pad, v_pad, B_pad);
        // CHECK_CUDA_LAUNCH_ERROR();
    }
}

template <typename T>
void linalg::tridiagonal_spike_solver(int      m,
                                      int      n,
                                      const T* lower_diag,
                                      const T* main_diag,
                                      const T* upper_diag,
                                      const T* B,
                                      T*       X,
                                      T**      lower_pad,
                                      T**      main_pad,
                                      T**      upper_pad,
                                      T**      B_pad,
                                      T**      w_pad,
                                      T**      v_pad,
                                      T**      mt_pad,
                                      T**      S_lower,
                                      T**      S_main,
                                      T**      S_upper,
                                      T**      S_B,
                                      T**      scratch,
                                      int**    mask,
                                      int      level)
{
    ROUTINE_TRACE("tridiagonal_spike_solver");

    constexpr int BLOCKDIM  = linalg::pivoting_data<T>::block_dim;
    constexpr int BLOCKSIZE = 256;
    constexpr int NCOLS = 1;
    constexpr int TILE_SIZE = BLOCKSIZE * BLOCKDIM;

    const int m_pad = ((m + TILE_SIZE - 1) / TILE_SIZE) * TILE_SIZE;

    //std::cout << "m_pad: " << m_pad << " nblocks: " << (m_pad / BLOCKDIM) << std::endl;

    const int s_size = 2 * m_pad / BLOCKDIM;


    // // test code for debugging
    // {
    //     int mm = 44;
    //     int mm_pad = 64; // multiple of the BLOCKDIM * BLOCKSIZE, 8 * 4
    //     int nn = 4;
    //     std::vector<T> lower_test(mm);
    //     std::vector<T> main_test(mm);
    //     std::vector<T> upper_test(mm);
    //     std::vector<T> B_test(mm * nn);

    //     std::vector<T> lower_pad_test(mm_pad);
    //     std::vector<T> main_pad_test(mm_pad);
    //     std::vector<T> upper_pad_test(mm_pad);
    //     std::vector<T> B_pad_test(mm_pad * nn);

    //     int count = 1;
    //     for(int i = 0; i < mm; ++i)
    //     {
    //         lower_test[i] = static_cast<T>(count);
    //         main_test[i] = static_cast<T>(count);
    //         upper_test[i] = static_cast<T>(count);
    //         for(int j = 0; j < nn; ++j)
    //         {
    //             B_test[j * mm + i] = static_cast<T>(count + 8 * j);
    //         }

    //         count++;

    //         if(count % 8 == 1)
    //         {
    //             count = 1;
    //         }
    //     }

    //     std::cout << "lower_test" << std::endl;
    //     for(int i = 0; i < mm; i++)
    //     {
    //         std::cout << lower_test[i] << " ";
    //     }
    //     std::cout << "" << std::endl;


    //     for(int i = 0; i < mm; i++)
    //     {
    //         for(int j = 0; j < nn; j++)
    //         {
    //             std::cout << B_test[j * mm + i] << " ";
    //         }
    //         std::cout << "" << std::endl;
    //     }
    //     std::cout << "" << std::endl;

    //     std::cout << "B_test" << std::endl;
    //     for(int i = 0; i < mm * nn; i++)
    //     {
    //         std::cout << B_test[i] << " ";
    //     }
    //     std::cout << "" << std::endl;

    //     T* d_lower_test;
    //     T* d_main_test;
    //     T* d_upper_test;
    //     T* d_B_test;
    //     T* d_lower_pad_test;
    //     T* d_main_pad_test;
    //     T* d_upper_pad_test;
    //     T* d_B_pad_test;

    //     CHECK_CUDA(cudaMalloc((void**)&d_lower_test, sizeof(T) * mm));
    //     CHECK_CUDA(cudaMalloc((void**)&d_main_test, sizeof(T) * mm));
    //     CHECK_CUDA(cudaMalloc((void**)&d_upper_test, sizeof(T) * mm));
    //     CHECK_CUDA(cudaMalloc((void**)&d_B_test, sizeof(T) * mm * nn));
    //     CHECK_CUDA(cudaMalloc((void**)&d_lower_pad_test, sizeof(T) * mm_pad));
    //     CHECK_CUDA(cudaMalloc((void**)&d_main_pad_test, sizeof(T) * mm_pad));
    //     CHECK_CUDA(cudaMalloc((void**)&d_upper_pad_test, sizeof(T) * mm_pad));
    //     CHECK_CUDA(cudaMalloc((void**)&d_B_pad_test, sizeof(T) * mm_pad * nn));

    //     CHECK_CUDA(cudaMemcpy(d_lower_test, lower_test.data(), sizeof(T) * mm, cudaMemcpyHostToDevice));
    //     CHECK_CUDA(cudaMemcpy(d_main_test, main_test.data(), sizeof(T) * mm, cudaMemcpyHostToDevice));
    //     CHECK_CUDA(cudaMemcpy(d_upper_test, upper_test.data(), sizeof(T) * mm, cudaMemcpyHostToDevice));
    //     CHECK_CUDA(cudaMemcpy(d_B_test, B_test.data(), sizeof(T) * mm * nn, cudaMemcpyHostToDevice));

    //     launch_data_marshaling_new<4, 8>(mm,
    //                                         mm_pad,
    //                                         d_lower_test,
    //                                         d_main_test,
    //                                         d_upper_test,
    //                                         d_lower_pad_test,
    //                                         d_main_pad_test,
    //                                         d_upper_pad_test);

    //     launch_data_marshaling_B_new<4, 8, 4>(mm,
    //                                         mm_pad,
    //                                         nn,
    //                                         d_B_test,
    //                                         d_B_pad_test);

    //     CHECK_CUDA(cudaMemcpy(lower_pad_test.data(), d_lower_pad_test, sizeof(T) * mm_pad, cudaMemcpyDeviceToHost));
    //     CHECK_CUDA(cudaMemcpy(main_pad_test.data(), d_main_pad_test, sizeof(T) * mm_pad, cudaMemcpyDeviceToHost));
    //     CHECK_CUDA(cudaMemcpy(upper_pad_test.data(), d_upper_pad_test, sizeof(T) * mm_pad, cudaMemcpyDeviceToHost));
    //     CHECK_CUDA(cudaMemcpy(B_pad_test.data(), d_B_pad_test, sizeof(T) * mm_pad * nn, cudaMemcpyDeviceToHost));

    //     std::cout << "lower_pad_test" << std::endl;
    //     for(int i = 0; i < mm_pad; i++)
    //     {
    //         std::cout << lower_pad_test[i] << " ";
    //     }
    //     std::cout << "" << std::endl;

    //     std::cout << "B_pad_test" << std::endl;
    //     for(int i = 0; i < mm_pad * nn; i++)
    //     {
    //         std::cout << B_pad_test[i] << " ";
    //     }
    //     std::cout << "" << std::endl;

    //     launch_reverse_data_marshaling_new<4, 8>(mm,
    //                                                mm_pad,
    //                                                d_lower_pad_test,
    //                                                d_main_pad_test,
    //                                                d_upper_pad_test,
    //                                                d_lower_test,
    //                                                d_main_test,
    //                                                d_upper_test);

    //     launch_reverse_data_marshaling_B_new<4, 8, 4>(mm,
    //                                         mm_pad,
    //                                         nn,
    //                                         d_B_pad_test,
    //                                         d_B_test);

    //     std::vector<T> lower_test_rev(mm);
    //     std::vector<T> main_test_rev(mm);
    //     std::vector<T> upper_test_rev(mm);
    //     std::vector<T> B_test_rev(mm * nn);

    //     CHECK_CUDA(cudaMemcpy(lower_test_rev.data(), d_lower_test, sizeof(T) * mm, cudaMemcpyDeviceToHost));
    //     CHECK_CUDA(cudaMemcpy(main_test_rev.data(), d_main_test, sizeof(T) * mm, cudaMemcpyDeviceToHost));
    //     CHECK_CUDA(cudaMemcpy(upper_test_rev.data(), d_upper_test, sizeof(T) * mm, cudaMemcpyDeviceToHost));
    //     CHECK_CUDA(cudaMemcpy(B_test_rev.data(), d_B_test, sizeof(T) * mm * nn, cudaMemcpyDeviceToHost));

    //     std::cout << "lower_test_rev" << std::endl;
    //     for(int i = 0; i < mm; i++)
    //     {
    //         std::cout << lower_test_rev[i] << " ";
    //     }
    //     std::cout << "" << std::endl;

    //     std::cout << "main_test_rev" << std::endl;
    //     for(int i = 0; i < mm; i++)
    //     {
    //         std::cout << main_test_rev[i] << " ";
    //     }
    //     std::cout << "" << std::endl;

    //     std::cout << "upper_test_rev" << std::endl;
    //     for(int i = 0; i < mm; i++)
    //     {
    //         std::cout << upper_test_rev[i] << " ";
    //     }
    //     std::cout << "" << std::endl;

    //     std::cout << "B_test_rev" << std::endl;
    //     for(int i = 0; i < mm * nn; i++)
    //     {
    //         std::cout << B_test_rev[i] << " ";
    //     }
    //     std::cout << "" << std::endl;

    //     bool pass = true;
    //     for(int i = 0; i < mm; i++)
    //     {
    //         if(lower_test[i] != lower_test_rev[i])
    //         {
    //             pass = false;
    //             std::cout << "lower_test mismatch at index " << i << ": " << lower_test[i] << " != " << lower_test_rev[i] << std::endl;
    //         }
    //         if(main_test[i] != main_test_rev[i])
    //         {
    //             pass = false;
    //             std::cout << "main_test mismatch at index " << i << ": " << main_test[i] << " != " << main_test_rev[i] << std::endl;
    //         }
    //         if(upper_test[i] != upper_test_rev[i])
    //         {
    //             pass = false;
    //             std::cout << "upper_test mismatch at index " << i << ": " << upper_test[i] << " != " << upper_test_rev[i] << std::endl;
    //         }
    //         for(int j = 0; j < nn; j++)
    //         {
    //             if(B_test[j * mm + i] != B_test_rev[j * mm + i])
    //             {
    //                 pass = false;
    //                 std::cout << "B_test mismatch at index (" << i << ", " << j << "): " << B_test[j * mm + i] << " != " << B_test_rev[j * mm + i] << std::endl;
    //             }
    //         }
    //     }

    //     if(pass)
    //     {
    //         std::cout << "All tests passed!" << std::endl;
    //     }

    //     CHECK_CUDA(cudaFree(d_lower_test));
    //     CHECK_CUDA(cudaFree(d_main_test));
    //     CHECK_CUDA(cudaFree(d_upper_test));
    //     CHECK_CUDA(cudaFree(d_B_test));
    //     CHECK_CUDA(cudaFree(d_lower_pad_test));
    //     CHECK_CUDA(cudaFree(d_main_pad_test));
    //     CHECK_CUDA(cudaFree(d_upper_pad_test));
    //     CHECK_CUDA(cudaFree(d_B_pad_test));
    // }

    launch_data_marshaling_new<BLOCKSIZE, BLOCKDIM>(m,
                                            m_pad,
                                            lower_diag,
                                            main_diag,
                                            upper_diag,
                                            lower_pad[level],
                                            main_pad[level],
                                            upper_pad[level]);

    launch_data_marshaling_B_new<BLOCKSIZE, BLOCKDIM, NCOLS>(m,
                                        m_pad,
                                        n,
                                        B,
                                        B_pad[level]);

    CHECK_CUDA(cudaMemset(w_pad[level], 0, sizeof(T) * m_pad));
    CHECK_CUDA(cudaMemset(v_pad[level], 0, sizeof(T) * m_pad));

    launch_LBMT_solve_wvmt<BLOCKSIZE, BLOCKDIM>(m_pad,
                                                lower_pad[level],
                                                main_pad[level],
                                                upper_pad[level],
                                                w_pad[level],
                                                v_pad[level],
                                                mt_pad[level]);

    launch_LBMT_solve_rhs<BLOCKSIZE, BLOCKDIM, NCOLS>(m_pad,
                                                n,
                                                lower_pad[level],
                                                main_pad[level],
                                                upper_pad[level],
                                                mt_pad[level],
                                                B_pad[level]);

    launch_fill_s_matrix<BLOCKSIZE, BLOCKDIM, NCOLS>(m_pad,
                                              n,
                                              w_pad[level],
                                              v_pad[level],
                                              B_pad[level],
                                              S_lower[level],
                                              S_main[level],
                                              S_upper[level],
                                              S_B[level]);

    if(s_size <= 8192)
    {
        tridiagonal_spike_solver_small(s_size,
                                       n,
                                       S_lower[level],
                                       S_main[level],
                                       S_upper[level],
                                       S_B[level],
                                       S_B[level],
                                       B_pad,
                                       mt_pad,
                                       scratch,
                                       mask,
                                       level);
    }
    else
    {
        if((level + 1) > pivoting_data<T>::tridiagonal_max_recursion_levels)
        {
            std::cout << "Error: Too many levels required " << level << std::endl;
            return;
        }

        tridiagonal_spike_solver(s_size,
                                 n,
                                 S_lower[level],
                                 S_main[level],
                                 S_upper[level],
                                 S_B[level],
                                 S_B[level], // reuse S_B as the rhs for the recursive call
                                 lower_pad,
                                 main_pad,
                                 upper_pad,
                                 B_pad,
                                 w_pad,
                                 v_pad,
                                 mt_pad,
                                 S_lower,
                                 S_main,
                                 S_upper,
                                 S_B,
                                 scratch,
                                 mask,
                                 level + 1);
    }

    launch_scatter_S_B_to_B_pad<BLOCKSIZE, BLOCKDIM, NCOLS>(m_pad, n, S_B[level], B_pad[level]);

    launch_backward_solve<BLOCKSIZE, BLOCKDIM, NCOLS>(m_pad, n, w_pad[level], v_pad[level], B_pad[level]);


    launch_reverse_data_marshaling_B_new<BLOCKSIZE, BLOCKDIM, NCOLS>(m,
                                        m_pad,
                                        n,
                                        B_pad[level],
                                        X);
}

// Explicit instantiations
template void linalg::tridiagonal_spike_solver<double>(int,
                                                       int,
                                                       const double*,
                                                       const double*,
                                                       const double*,
                                                       const double*,
                                                       double*,
                                                       double**,
                                                       double**,
                                                       double**,
                                                       double**,
                                                       double**,
                                                       double**,
                                                       double**,
                                                       double**,
                                                       double**,
                                                       double**,
                                                       double**,
                                                       double**,
                                                       int**,
                                                       int);
template void linalg::tridiagonal_spike_solver<float>(int,
                                                      int,
                                                      const float*,
                                                      const float*,
                                                      const float*,
                                                      const float*,
                                                      float*,
                                                      float**,
                                                      float**,
                                                      float**,
                                                      float**,
                                                      float**,
                                                      float**,
                                                      float**,
                                                      float**,
                                                      float**,
                                                      float**,
                                                      float**,
                                                      float**,
                                                      int**,
                                                      int);
