//********************************************************************************
//
// MIT License
//
// Copyright(c) 2026 James Sandham
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this softwareand associated documentation files(the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and /or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions :
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
//********************************************************************************

#ifndef TRIDIAGONAL_SPIKE_KERNELS_H
#define TRIDIAGONAL_SPIKE_KERNELS_H

#include <assert.h>

#include "common.cuh"
#include "pivot_mask.cuh"

template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, typename T>
__global__ void data_marshaling_new_kernel(int m,
                                           int m_pad,
                                           const T* __restrict__ lower,
                                           const T* __restrict__ main,
                                           const T* __restrict__ upper,
                                           T* __restrict__ lower_pad,
                                           T* __restrict__ main_pad,
                                           T* __restrict__ upper_pad)
{
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    for(int i = 0; i < BLOCKDIM; ++i)
    {
        // assert((BLOCKSIZE * BLOCKDIM * bid + BLOCKSIZE * i + tid) < m_pad);

        if((BLOCKSIZE * BLOCKDIM * bid + BLOCKSIZE * i + tid) < m_pad)
        {
            lower_pad[BLOCKSIZE * BLOCKDIM * bid + BLOCKSIZE * i + tid]
                = ((BLOCKSIZE * BLOCKDIM * bid + BLOCKDIM * tid + i) < m)
                    ? lower[BLOCKSIZE * BLOCKDIM * bid + BLOCKDIM * tid + i]
                    : T(0);
            main_pad[BLOCKSIZE * BLOCKDIM * bid + BLOCKSIZE * i + tid]
                = ((BLOCKSIZE * BLOCKDIM * bid + BLOCKDIM * tid + i) < m)
                    ? main[BLOCKSIZE * BLOCKDIM * bid + BLOCKDIM * tid + i]
                    : T(1);
            upper_pad[BLOCKSIZE * BLOCKDIM * bid + BLOCKSIZE * i + tid]
                = ((BLOCKSIZE * BLOCKDIM * bid + BLOCKDIM * tid + i) < m)
                    ? upper[BLOCKSIZE * BLOCKDIM * bid + BLOCKDIM * tid + i]
                    : T(0);
        }
    }
}

template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, typename T>
__global__ void reverse_data_marshaling_new_kernel(int m,
                                                   int m_pad,
                                                   const T* __restrict__ lower_pad,
                                                   const T* __restrict__ main_pad,
                                                   const T* __restrict__ upper_pad,
                                                   T* __restrict__ lower,
                                                   T* __restrict__ main,
                                                   T* __restrict__ upper)
{
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    for(int i = 0; i < BLOCKDIM; ++i)
    {
        if((BLOCKSIZE * BLOCKDIM * bid + BLOCKDIM * tid + i) < m)
        {
            assert((BLOCKSIZE * BLOCKDIM * bid + BLOCKSIZE * i + tid) < m_pad);

            lower[BLOCKSIZE * BLOCKDIM * bid + BLOCKDIM * tid + i]
                = lower_pad[BLOCKSIZE * BLOCKDIM * bid + BLOCKSIZE * i + tid];
            main[BLOCKSIZE * BLOCKDIM * bid + BLOCKDIM * tid + i]
                = main_pad[BLOCKSIZE * BLOCKDIM * bid + BLOCKSIZE * i + tid];
            upper[BLOCKSIZE * BLOCKDIM * bid + BLOCKDIM * tid + i]
                = upper_pad[BLOCKSIZE * BLOCKDIM * bid + BLOCKSIZE * i + tid];
        }
    }
}

template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, uint32_t NCOLS, typename T>
__device__ void data_marshaling_B_new_device(
    int m, int m_pad, int n, const T* __restrict__ B, T* __restrict__ B_pad)
{
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    T* B_pad_ptr = B_pad + bid * BLOCKSIZE * BLOCKDIM * NCOLS;

    for(int i = 0; i < BLOCKDIM; ++i)
    {
        for(int j = 0; j < NCOLS; ++j)
        {
            //assert(
            //    (BLOCKSIZE * BLOCKDIM * NCOLS * bid + BLOCKSIZE * NCOLS * i + (BLOCKSIZE * j + tid))
            //    < m_pad * NCOLS);

            B_pad_ptr[BLOCKSIZE * NCOLS * i + (BLOCKSIZE * j + tid)]
                = ((BLOCKSIZE * BLOCKDIM * bid + BLOCKDIM * tid + i) < m)
                      ? B[(BLOCKSIZE * BLOCKDIM * bid + BLOCKDIM * tid + i) + j * m]
                      : T(0);
        }
    }

    // bid * BLOCKSIZE * BLOCKDIM + BLOCKSIZE * i + tid
}

template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, uint32_t NCOLS, typename T>
__global__ void data_marshaling_B_new_kernel(
    int m, int m_pad, int n, const T* __restrict__ B, T* __restrict__ B_pad)
{
    const int num_blocks = (n - 1) / NCOLS + 1;

    for(int batch = blockIdx.y; batch < num_blocks; batch += gridDim.y)
    {
        data_marshaling_B_new_device<BLOCKSIZE, BLOCKDIM, NCOLS>(
            m, m_pad, n, B + batch * NCOLS * m, B_pad + batch * NCOLS * m_pad);
    }
}

template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, uint32_t NCOLS, typename T>
__device__ void reverse_data_marshaling_B_new_device(
    int m, int m_pad, int n, const T* __restrict__ B_pad, T* __restrict__ B)
{
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    for(int i = 0; i < BLOCKDIM; ++i)
    {
        for(int j = 0; j < NCOLS; ++j)
        {
            if((BLOCKSIZE * BLOCKDIM * bid + BLOCKDIM * tid + i) < m)
            {
                //assert((BLOCKSIZE * BLOCKDIM * NCOLS * bid + BLOCKSIZE * NCOLS * i
                //        + (BLOCKSIZE * j + tid))
                //       < m_pad * NCOLS);

                B[(BLOCKSIZE * BLOCKDIM * bid + BLOCKDIM * tid + i) + j * m]
                    = B_pad[BLOCKSIZE * BLOCKDIM * NCOLS * bid + BLOCKSIZE * NCOLS * i
                            + (BLOCKSIZE * j + tid)];
            }
        }
    }
}

template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, uint32_t NCOLS, typename T>
__global__ void reverse_data_marshaling_B_new_kernel(
    int m, int m_pad, int n, const T* __restrict__ B_pad, T* __restrict__ B)
{
    const int num_blocks = (n - 1) / NCOLS + 1;

    for(int batch = blockIdx.y; batch < num_blocks; batch += gridDim.y)
    {
        reverse_data_marshaling_B_new_device<BLOCKSIZE, BLOCKDIM, NCOLS>(
            m, m_pad, n, B_pad + batch * NCOLS * m_pad, B + batch * NCOLS * m);
    }
}

template <typename T>
__host__ __device__ bool bunch_kaufman_criterion(T ak_1, T ak_2, T bk, T bk_1, T ck, T ck_1)
{
    const T kappa = static_cast<T>(0.5) * (sqrt(static_cast<T>(5.0)) - static_cast<T>(1.0));

    T sigma = static_cast<T>(0);
    sigma   = max(static_cast<T>(abs(ak_1)), static_cast<T>(abs(ak_2)));
    sigma   = max(static_cast<T>(abs(bk_1)), sigma);
    sigma   = max(static_cast<T>(abs(ck)), sigma);
    sigma   = max(static_cast<T>(abs(ck_1)), sigma);

    return abs(bk) * sigma >= kappa * abs(ak_1 * ck);
}

template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, typename T>
__global__ void LBMT_solve_wvmt_kernel(int m_pad,
                                       const T* __restrict__ lower,
                                       const T* __restrict__ main,
                                       const T* __restrict__ upper,
                                       T* __restrict__ w,
                                       T* __restrict__ v,
                                       T* __restrict__ mt)
{
    static_assert(BLOCKDIM >= 2);

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    // const int gid = tid + BLOCKSIZE * bid;

    const int offset = BLOCKSIZE * BLOCKDIM * bid;

    const T* lower_ptr = lower + offset;
    const T* main_ptr  = main + offset;
    const T* upper_ptr = upper + offset;
    T* w_ptr     = w + offset;
    T* v_ptr     = v + offset;
    T* mt_ptr    = mt + offset;
    //const int nblocks = m_pad / BLOCKDIM;

    //if(gid >= nblocks)
    //{
    //    return;
    //}

    T bk = main_ptr[tid];

    PivotMask<BLOCKDIM> pivot_mask{};

    w_ptr[tid]                              = lower_ptr[tid];
    v_ptr[tid + (BLOCKDIM - 1) * BLOCKSIZE] = upper_ptr[tid + (BLOCKDIM - 1) * BLOCKSIZE];

    int k = 0;
    while(k < BLOCKDIM)
    {
        T ck   = upper_ptr[BLOCKSIZE * k + tid];
        T ck_1 = (k < (BLOCKDIM - 1)) ? upper_ptr[BLOCKSIZE * (k + 1) + tid] : static_cast<T>(0);
        T bk_1 = (k < (BLOCKDIM - 1)) ? main_ptr[BLOCKSIZE * (k + 1) + tid] : static_cast<T>(0);
        T ak_1 = (k < (BLOCKDIM - 1)) ? lower_ptr[BLOCKSIZE * (k + 1) + tid] : static_cast<T>(0);
        T ak_2 = (k < (BLOCKDIM - 2)) ? lower_ptr[BLOCKSIZE * (k + 2) + tid] : static_cast<T>(0);

        // decide whether we should use 1x1 or 2x2 pivoting using Bunch-Kaufman
        // pivoting criteria
        const bool use_1x1_pivot = bunch_kaufman_criterion(ak_1, ak_2, bk, bk_1, ck, ck_1);

        // 1x1 pivoting
        if(use_1x1_pivot || k == (BLOCKDIM - 1))
        {
            const T inv_bk = static_cast<T>(1) / bk;

            const T wk = w_ptr[BLOCKSIZE * k + tid];
            const T vk = v_ptr[BLOCKSIZE * k + tid];

            w_ptr[BLOCKSIZE * k + tid]  = wk * inv_bk;
            v_ptr[BLOCKSIZE * k + tid]  = vk * inv_bk;
            mt_ptr[BLOCKSIZE * k + tid] = ck * inv_bk;

            pivot_mask.set_pivoting_to_1x1(k);

            if(k < (BLOCKDIM - 1))
            {
                w_ptr[BLOCKSIZE * (k + 1) + tid] += -ak_1 * wk * inv_bk;
            }

            if(k < (BLOCKDIM - 1))
            {
                bk_1 = bk_1 - ak_1 * ck * inv_bk;
            }

            bk = bk_1;

            k += 1;
        }
        else
        {
            const T det = static_cast<T>(1) / (bk * bk_1 - ak_1 * ck);

            const T wk   = w_ptr[BLOCKSIZE * k + tid];
            const T wk_1 = w_ptr[BLOCKSIZE * (k + 1) + tid];
            const T vk   = v_ptr[BLOCKSIZE * k + tid];
            const T vk_1 = v_ptr[BLOCKSIZE * (k + 1) + tid];

            w_ptr[BLOCKSIZE * k + tid]  = (bk_1 * wk - ck * wk_1) * det;
            v_ptr[BLOCKSIZE * k + tid]  = (bk_1 * vk - ck * vk_1) * det;
            mt_ptr[BLOCKSIZE * k + tid] = -ck * ck_1 * det;

            pivot_mask.set_pivoting_to2x2(k);

            if(k < (BLOCKDIM - 1))
            {
                w_ptr[BLOCKSIZE * (k + 1) + tid]  = (-ak_1 * wk + bk * wk_1) * det;
                v_ptr[BLOCKSIZE * (k + 1) + tid]  = (-ak_1 * vk + bk * vk_1) * det;
                mt_ptr[BLOCKSIZE * (k + 1) + tid] = bk * ck_1 * det;

                pivot_mask.set_pivoting_to2x2(k + 1);
            }

            T bk_2 = static_cast<T>(0);

            if(k < (BLOCKDIM - 2))
            {
                w_ptr[BLOCKSIZE * (k + 2) + tid] += -(-ak_1 * ak_2 * wk + ak_2 * bk * wk_1) * det;
            }

            if(k < (BLOCKDIM - 2))
            {
                bk_2 = main_ptr[BLOCKSIZE * (k + 2) + tid];
                bk_2 = bk_2 - ak_2 * bk * ck_1 * det;
            }

            bk = bk_2;
            k += 2;
        }
    }

    assert(k == BLOCKDIM);
    // at this point k = BLOCKDIM. Could just set k = BLOCKDIM - 1 here
    k--;

    k -= pivot_mask.get_pivoting(k);

    // backward solve (M^T * w = w, M^T * v = v, and M^T * rhs = rhs)
    while(k >= 0)
    {
        if(pivot_mask.get_pivoting(k) == 1)
        {
            const T tmp = mt_ptr[BLOCKSIZE * k + tid];

            w_ptr[BLOCKSIZE * k + tid] += -tmp * w_ptr[BLOCKSIZE * (k + 1) + tid];
            v_ptr[BLOCKSIZE * k + tid] += -tmp * v_ptr[BLOCKSIZE * (k + 1) + tid];

            k -= 1;
        }
        else
        {
            const T tmp1 = mt_ptr[BLOCKSIZE * k + tid];
            const T tmp2 = mt_ptr[BLOCKSIZE * (k - 1) + tid];

            w_ptr[BLOCKSIZE * k + tid] += -tmp1 * w_ptr[BLOCKSIZE * (k + 1) + tid];
            w_ptr[BLOCKSIZE * (k - 1) + tid] += -tmp2 * w_ptr[BLOCKSIZE * (k + 1) + tid];
            v_ptr[BLOCKSIZE * k + tid] += -tmp1 * v_ptr[BLOCKSIZE * (k + 1) + tid];
            v_ptr[BLOCKSIZE * (k - 1) + tid] += -tmp2 * v_ptr[BLOCKSIZE * (k + 1) + tid];

            k -= 2;
        }
    }
}

template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, uint32_t NCOLS, typename T>
__device__ void LBMT_solve_rhs_device(int m_pad,
                                      int n,
                                      const T* __restrict__ lower,
                                      const T* __restrict__ main,
                                      const T* __restrict__ upper,
                                      const T* __restrict__ mt,
                                      T* __restrict__ rhs)
{
    static_assert(BLOCKDIM >= 2);

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    // const int gid = tid + BLOCKSIZE * bid;

    // const int nblocks = m_pad / BLOCKDIM;

    // if(gid >= nblocks)
    // {
    //     return;
    // }

    const int offset     = BLOCKSIZE * BLOCKDIM * bid;
    const int rhs_offset = BLOCKSIZE * BLOCKDIM * NCOLS * bid;

    const T* lower_ptr = lower + offset;
    const T* main_ptr  = main + offset;
    const T* upper_ptr = upper + offset;
    const T* mt_ptr    = mt + offset;
    T* rhs_ptr   = rhs + rhs_offset;

    T bk = main_ptr[tid];

    PivotMask<BLOCKDIM> pivot_mask{};

    int k = 0;
    while(k < BLOCKDIM)
    {
        T ck   = upper_ptr[BLOCKSIZE * k + tid];
        T ck_1 = (k < (BLOCKDIM - 1)) ? upper_ptr[BLOCKSIZE * (k + 1) + tid] : static_cast<T>(0);
        T bk_1 = (k < (BLOCKDIM - 1)) ? main_ptr[BLOCKSIZE * (k + 1) + tid] : static_cast<T>(0);
        T ak_1 = (k < (BLOCKDIM - 1)) ? lower_ptr[BLOCKSIZE * (k + 1) + tid] : static_cast<T>(0);
        T ak_2 = (k < (BLOCKDIM - 2)) ? lower_ptr[BLOCKSIZE * (k + 2) + tid] : static_cast<T>(0);

        // decide whether we should use 1x1 or 2x2 pivoting using Bunch-Kaufman
        // pivoting criteria
        const bool use_1x1_pivot = bunch_kaufman_criterion(ak_1, ak_2, bk, bk_1, ck, ck_1);

        // 1x1 pivoting
        if(use_1x1_pivot || k == (BLOCKDIM - 1))
        {
            const T inv_bk = static_cast<T>(1) / bk;

            pivot_mask.set_pivoting_to_1x1(k);

            // L * B * x = y
            for(int c = 0; c < NCOLS; ++c)
            {
                const T rhsk = rhs_ptr[BLOCKSIZE * NCOLS * k + BLOCKSIZE * c + tid] * inv_bk;

                rhs_ptr[BLOCKSIZE * NCOLS * k + BLOCKSIZE * c + tid] = rhsk;

                if(k < (BLOCKDIM - 1))
                {
                    rhs_ptr[BLOCKSIZE * NCOLS * (k + 1) + BLOCKSIZE * c + tid] += -(ak_1 * rhsk);
                }
            }

            if(k < (BLOCKDIM - 1))
            {
                bk_1 = bk_1 - ak_1 * ck * inv_bk;
            }

            bk = bk_1;

            k += 1;
        }
        else
        {
            const T det = static_cast<T>(1) / (bk * bk_1 - ak_1 * ck);

            pivot_mask.set_pivoting_to2x2(k);

            if(k < (BLOCKDIM - 1))
            {
                pivot_mask.set_pivoting_to2x2(k + 1);
            }

            T bk_2 = static_cast<T>(0);

            // |bk   ck  ||xk  |   |rhsk   |
            // |ak_1 bk_1||xk_1| = |rhsk _1|
            //
            //inv = 1 / (bk * bk_1 - ak_1 * ck) |bk_1 -ck  |
            //                                  |-ak_1  bk |

            // L * B * x = y
            for(int c = 0; c < NCOLS; ++c)
            {
                const T rhsk   = rhs_ptr[BLOCKSIZE * NCOLS * k + BLOCKSIZE * c + tid] * det;
                const T rhsk_1 = rhs_ptr[BLOCKSIZE * NCOLS * (k + 1) + BLOCKSIZE * c + tid] * det;

                rhs_ptr[BLOCKSIZE * NCOLS * k + BLOCKSIZE * c + tid] = (bk_1 * rhsk - ck * rhsk_1);
                rhs_ptr[BLOCKSIZE * NCOLS * (k + 1) + BLOCKSIZE * c + tid]
                    = (-ak_1 * rhsk + bk * rhsk_1);

                if(k < (BLOCKDIM - 2))
                {
                    rhs_ptr[BLOCKSIZE * NCOLS * (k + 2) + BLOCKSIZE * c + tid]
                        += -(-ak_1 * ak_2 * rhsk + ak_2 * bk * rhsk_1);
                }
            }

            if(k < (BLOCKDIM - 2))
            {
                bk_2 = main_ptr[BLOCKSIZE * NCOLS * (k + 2) + tid];
                bk_2 = bk_2 - ak_2 * bk * ck_1 * det;
            }

            bk = bk_2;
            k += 2;
        }
    }

    assert(k == BLOCKDIM);
    // at this point k = BLOCKDIM. Could just set k = BLOCKDIM - 1 here
    k--;

    k -= pivot_mask.get_pivoting(k);

    // backward solve (M^T * w = w, M^T * v = v, and M^T * rhs = rhs)
    while(k >= 0)
    {
        if(pivot_mask.get_pivoting(k) == 1)
        {
            const T tmp = mt_ptr[BLOCKSIZE * k + tid];

            for(int c = 0; c < NCOLS; ++c)
            {
                rhs_ptr[BLOCKSIZE * NCOLS * k + BLOCKSIZE * c + tid]
                    += -tmp * rhs_ptr[BLOCKSIZE * NCOLS * (k + 1) + BLOCKSIZE * c + tid];
            }

            k -= 1;
        }
        else
        {
            const T tmp1 = mt_ptr[BLOCKSIZE * k + tid];
            const T tmp2 = mt_ptr[BLOCKSIZE * (k - 1) + tid];

            for(int c = 0; c < NCOLS; ++c)
            {
                rhs_ptr[BLOCKSIZE * NCOLS * k + BLOCKSIZE * c + tid]
                    += -tmp1 * rhs_ptr[BLOCKSIZE * NCOLS * (k + 1) + BLOCKSIZE * c + tid];
                rhs_ptr[BLOCKSIZE * NCOLS * (k - 1) + BLOCKSIZE * c + tid]
                    += -tmp2 * rhs_ptr[BLOCKSIZE * NCOLS * (k + 1) + BLOCKSIZE * c + tid];
            }

            k -= 2;
        }
    }
}

template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, uint32_t NCOLS, typename T>
__global__ void LBMT_solve_rhs_kernel(int m_pad,
                                      int n,
                                      const T* __restrict__ lower,
                                      const T* __restrict__ main,
                                      const T* __restrict__ upper,
                                      const T* __restrict__ mt,
                                      T* __restrict__ rhs)
{
    const int num_blocks = (n - 1) / NCOLS + 1;

    for(int batch = blockIdx.y; batch < num_blocks; batch += gridDim.y)
    {
        LBMT_solve_rhs_device<BLOCKSIZE, BLOCKDIM, NCOLS>(
            m_pad, n, lower, main, upper, mt, rhs + batch * NCOLS * m_pad);
    }
}

// template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, typename T>
// __global__ void LBMT_solve_kernel(int m_pad,
//                                   int n,
//                                   const T* __restrict__ lower,
//                                   const T* __restrict__ main,
//                                   const T* __restrict__ upper,
//                                   T* __restrict__ w,
//                                   T* __restrict__ v,
//                                   T* __restrict__ mt,
//                                   T* __restrict__ rhs)
// {
//     static_assert(BLOCKDIM >= 2);

//     const int tid = threadIdx.x;
//     const int bid = blockIdx.x;
//     // const int gid = tid + BLOCKSIZE * bid;

//     // const int nblocks = m_pad / BLOCKDIM;

//     // if(gid >= nblocks)
//     // {
//     //     return;
//     // }

//     const int offset = BLOCKSIZE * BLOCKDIM * bid;

//     T* lower_ptr = const_cast<T*>(lower) + offset;
//     T* main_ptr  = const_cast<T*>(main) + offset;
//     T* upper_ptr = const_cast<T*>(upper) + offset;
//     T* w_ptr     = w + offset;
//     T* v_ptr     = v + offset;
//     T* mt_ptr    = mt + offset;
//     T* rhs_ptr   = rhs + offset;

//     T bk = main_ptr[tid];

//     PivotMask<BLOCKDIM> pivot_mask{};

//     w_ptr[tid]                              = lower_ptr[tid];
//     v_ptr[tid + (BLOCKDIM - 1) * BLOCKSIZE] = upper_ptr[tid + (BLOCKDIM - 1) * BLOCKSIZE];

//     int k = 0;
//     while(k < BLOCKDIM)
//     {
//         T ck   = upper_ptr[BLOCKSIZE * k + tid];
//         T ck_1 = (k < (BLOCKDIM - 1)) ? upper_ptr[BLOCKSIZE * (k + 1) + tid] : static_cast<T>(0);
//         T bk_1 = (k < (BLOCKDIM - 1)) ? main_ptr[BLOCKSIZE * (k + 1) + tid] : static_cast<T>(0);
//         T ak_1 = (k < (BLOCKDIM - 1)) ? lower_ptr[BLOCKSIZE * (k + 1) + tid] : static_cast<T>(0);
//         T ak_2 = (k < (BLOCKDIM - 2)) ? lower_ptr[BLOCKSIZE * (k + 2) + tid] : static_cast<T>(0);

//         // decide whether we should use 1x1 or 2x2 pivoting using Bunch-Kaufman
//         // pivoting criteria
//         const bool use_1x1_pivot = bunch_kaufman_criterion(ak_1, ak_2, bk, bk_1, ck, ck_1);

//         // 1x1 pivoting
//         if(use_1x1_pivot || k == (BLOCKDIM - 1))
//         {
//             const T inv_bk = static_cast<T>(1) / bk;

//             const T wk = w_ptr[BLOCKSIZE * k + tid];
//             const T vk = v_ptr[BLOCKSIZE * k + tid];

//             w_ptr[BLOCKSIZE * k + tid]  = wk * inv_bk;
//             v_ptr[BLOCKSIZE * k + tid]  = vk * inv_bk;
//             mt_ptr[BLOCKSIZE * k + tid] = ck * inv_bk;

//             pivot_mask.set_pivoting_to_1x1(k);

//             if(k < (BLOCKDIM - 1))
//             {
//                 w_ptr[BLOCKSIZE * (k + 1) + tid] += -ak_1 * wk * inv_bk;
//             }

//             // L * B * x = y
//             const T rhsk = rhs_ptr[BLOCKSIZE * k + tid] * inv_bk;

//             rhs_ptr[BLOCKSIZE * k + tid] = rhsk;

//             if(k < (BLOCKDIM - 1))
//             {
//                 rhs_ptr[BLOCKSIZE * (k + 1) + tid] += -(ak_1 * rhsk);

//                 bk_1 = bk_1 - ak_1 * ck * inv_bk;
//             }

//             bk = bk_1;

//             k += 1;
//         }
//         else
//         {
//             const T det = static_cast<T>(1) / (bk * bk_1 - ak_1 * ck);

//             const T wk   = w_ptr[BLOCKSIZE * k + tid];
//             const T wk_1 = w_ptr[BLOCKSIZE * (k + 1) + tid];
//             const T vk   = v_ptr[BLOCKSIZE * k + tid];
//             const T vk_1 = v_ptr[BLOCKSIZE * (k + 1) + tid];

//             w_ptr[BLOCKSIZE * k + tid]  = (bk_1 * wk - ck * wk_1) * det;
//             v_ptr[BLOCKSIZE * k + tid]  = (bk_1 * vk - ck * vk_1) * det;
//             mt_ptr[BLOCKSIZE * k + tid] = -ck * ck_1 * det;

//             pivot_mask.set_pivoting_to2x2(k);

//             if(k < (BLOCKDIM - 1))
//             {
//                 w_ptr[BLOCKSIZE * (k + 1) + tid]  = (-ak_1 * wk + bk * wk_1) * det;
//                 v_ptr[BLOCKSIZE * (k + 1) + tid]  = (-ak_1 * vk + bk * vk_1) * det;
//                 mt_ptr[BLOCKSIZE * (k + 1) + tid] = bk * ck_1 * det;

//                 pivot_mask.set_pivoting_to2x2(k + 1);
//             }

//             T bk_2 = static_cast<T>(0);

//             if(k < (BLOCKDIM - 2))
//             {
//                 w_ptr[BLOCKSIZE * (k + 2) + tid] += -(-ak_1 * ak_2 * wk + ak_2 * bk * wk_1) * det;
//             }

//             // |bk   ck  ||xk  |   |rhsk   |
//             // |ak_1 bk_1||xk_1| = |rhsk _1|
//             //
//             //inv = 1 / (bk * bk_1 - ak_1 * ck) |bk_1 -ck  |
//             //                                  |-ak_1  bk |

//             // L * B * x = y
//             const T rhsk   = rhs_ptr[BLOCKSIZE * k + tid] * det;
//             const T rhsk_1 = rhs_ptr[BLOCKSIZE * (k + 1) + tid] * det;

//             rhs_ptr[BLOCKSIZE * k + tid]       = (bk_1 * rhsk - ck * rhsk_1);
//             rhs_ptr[BLOCKSIZE * (k + 1) + tid] = (-ak_1 * rhsk + bk * rhsk_1);

//             if(k < (BLOCKDIM - 2))
//             {
//                 rhs_ptr[BLOCKSIZE * (k + 2) + tid] += -(-ak_1 * ak_2 * rhsk + ak_2 * bk * rhsk_1);

//                 bk_2 = main_ptr[BLOCKSIZE * (k + 2) + tid];
//                 bk_2 = bk_2 - ak_2 * bk * ck_1 * det;
//             }

//             bk = bk_2;
//             k += 2;
//         }
//     }

//     assert(k == BLOCKDIM);
//     // at this point k = BLOCKDIM. Could just set k = BLOCKDIM - 1 here
//     k--;

//     k -= pivot_mask.get_pivoting(k);

//     // backward solve (M^T * w = w, M^T * v = v, and M^T * rhs = rhs)
//     while(k >= 0)
//     {
//         if(pivot_mask.get_pivoting(k) == 1)
//         {
//             const T tmp = mt_ptr[BLOCKSIZE * k + tid];

//             w_ptr[BLOCKSIZE * k + tid] += -tmp * w_ptr[BLOCKSIZE * (k + 1) + tid];
//             v_ptr[BLOCKSIZE * k + tid] += -tmp * v_ptr[BLOCKSIZE * (k + 1) + tid];
//             rhs_ptr[BLOCKSIZE * k + tid] += -tmp * rhs_ptr[BLOCKSIZE * (k + 1) + tid];

//             k -= 1;
//         }
//         else
//         {
//             const T tmp1 = mt_ptr[BLOCKSIZE * k + tid];
//             const T tmp2 = mt_ptr[BLOCKSIZE * (k - 1) + tid];

//             w_ptr[BLOCKSIZE * k + tid] += -tmp1 * w_ptr[BLOCKSIZE * (k + 1) + tid];
//             w_ptr[BLOCKSIZE * (k - 1) + tid] += -tmp2 * w_ptr[BLOCKSIZE * (k + 1) + tid];
//             v_ptr[BLOCKSIZE * k + tid] += -tmp1 * v_ptr[BLOCKSIZE * (k + 1) + tid];
//             v_ptr[BLOCKSIZE * (k - 1) + tid] += -tmp2 * v_ptr[BLOCKSIZE * (k + 1) + tid];
//             rhs_ptr[BLOCKSIZE * k + tid] += -tmp1 * rhs_ptr[BLOCKSIZE * (k + 1) + tid];
//             rhs_ptr[BLOCKSIZE * (k - 1) + tid] += -tmp2 * rhs_ptr[BLOCKSIZE * (k + 1) + tid];

//             k -= 2;
//         }
//     }
// }

template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, uint32_t NCOLS, typename T>
__device__ void fill_s_matrix_device(int m_pad,
                                     int n,
                                     const T* __restrict__ w,
                                     const T* __restrict__ v,
                                     const T* __restrict__ rhs,
                                     T* __restrict__ S_lower,
                                     T* __restrict__ S_main,
                                     T* __restrict__ S_upper,
                                     T* __restrict__ S_rhs,
                                     bool write_s_matrix)
{
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = tid + BLOCKSIZE * bid;

    const int nblocks = m_pad / BLOCKDIM;
    const int s_size  = 2 * nblocks;

    const T* v_ptr   = v + bid * BLOCKDIM * BLOCKSIZE;
    const T* w_ptr   = w + bid * BLOCKDIM * BLOCKSIZE;
    const T* rhs_ptr = rhs + bid * BLOCKDIM * BLOCKSIZE * NCOLS;

    if(write_s_matrix && gid < nblocks)
    {
        S_upper[2 * gid]     = v_ptr[tid];
        S_upper[2 * gid + 1] = static_cast<T>(1);

        S_lower[2 * gid]     = static_cast<T>(1);
        S_lower[2 * gid + 1] = w_ptr[tid + BLOCKSIZE * (BLOCKDIM - 1)];
    }

    if(write_s_matrix && gid < nblocks)
    {
        S_main[2 * gid] = (gid == 0) ? static_cast<T>(1) : w_ptr[tid];
        S_main[2 * gid + 1]
            = (gid == (nblocks - 1)) ? static_cast<T>(1) : v_ptr[tid + BLOCKSIZE * (BLOCKDIM - 1)];
    }

    if(write_s_matrix && gid == 0)
    {
        S_lower[2 * gid]     = static_cast<T>(0);
        S_lower[2 * gid + 1] = static_cast<T>(0);
    }
    if(write_s_matrix && gid == (nblocks - 1))
    {
        S_upper[2 * gid]     = static_cast<T>(0);
        S_upper[2 * gid + 1] = static_cast<T>(0);
    }

    if(gid < nblocks)
    {
        for(int c = 0; c < NCOLS; c++)
        {
            S_rhs[2 * gid + s_size * c] = rhs_ptr[tid + BLOCKSIZE * c];
            S_rhs[2 * gid + 1 + s_size * c]
                = rhs_ptr[tid + BLOCKSIZE * c + NCOLS * BLOCKSIZE * (BLOCKDIM - 1)];
        }
    }
}

template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, uint32_t NCOLS, typename T>
__global__ void fill_s_matrix_kernel(int m_pad,
                                     int n,
                                     const T* __restrict__ w,
                                     const T* __restrict__ v,
                                     const T* __restrict__ rhs,
                                     T* __restrict__ S_lower,
                                     T* __restrict__ S_main,
                                     T* __restrict__ S_upper,
                                     T* __restrict__ S_rhs)
{
    const int num_blocks = (n - 1) / NCOLS + 1;
    const int s_size     = 2 * m_pad / BLOCKDIM;

    for(int batch = blockIdx.y; batch < num_blocks; batch += gridDim.y)
    {
        fill_s_matrix_device<BLOCKSIZE, BLOCKDIM, NCOLS>(m_pad,
                                                         n,
                                                         w,
                                                         v,
                                                         rhs + batch * NCOLS * m_pad,
                                                         S_lower,
                                                         S_main,
                                                         S_upper,
                                                         S_rhs + batch * NCOLS * s_size,
                                                         batch == 0);
    }
}

// Kernel that combines the swap-adjacent-pairs and scatter-to-B_pad steps that
// previously ran on the host.  Each thread i in [0, s_size/2) handles one pair
// of output elements, applying the same index permutation as the two host loops:
//
//   for(i = 1; i < s_size-1; i += 2)  swap(y[i], y[i+1]);
//   for(i = 0; i < s_size/2; i++)
//       B_pad[i]        = y[2*i];
//       B_pad[i+stride] = y[2*i+1];
//
// The swap is folded into the read so no intermediate storage is needed.
// Grid: dim3((s_size/2 + BLOCKSIZE-1) / BLOCKSIZE, n)
//
// for(int i = 1; i < s_size - 1; i += 2)
// {
//     T temp      = h_y[i];
//     h_y[i]      = h_y[i + 1];
//     h_y[i + 1]  = temp;
// }
// for(int i = 0; i < s_size / 2; i++)
// {
//     h_B_pad[i]                                       = h_y[2 * i];
//     h_B_pad[i + (m_pad / BLOCKDIM) * (BLOCKDIM - 1)] = h_y[2 * i + 1];
// }
template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, uint32_t NCOLS, typename T>
__device__ void scatter_S_B_to_B_pad_device(int m_pad, int n, const T* __restrict__ S_B, T* __restrict__ B_pad)
{
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = tid + BLOCKSIZE * bid;

    const int nblocks = m_pad / BLOCKDIM;
    const int s_size  = 2 * nblocks;

    if(gid >= nblocks)
        return;

    // const int stride = (m_pad / BLOCKDIM) * (BLOCKDIM - 1);

    T* B_pad_ptr = B_pad + bid * BLOCKDIM * BLOCKSIZE * NCOLS;

    for(int c = 0; c < NCOLS; c++)
    {
        // After the swap loop, element at position 2*gid is:
        //   gid == 0  -> S_B[0]       (not touched by the swap)
        //   gid  > 0  -> S_B[2*gid - 1] (position 2*gid was swapped with 2*gid-1)
        const T val_even = (gid == 0) ? S_B[0 + s_size * c] : S_B[2 * gid - 1 + s_size * c];

        // After the swap loop, element at position 2*gid+1 is:
        //   2*gid+1 < s_size-1  -> S_B[2*gid + 2] (swapped with its right neighbour)
        //   2*gid+1 == s_size-1 -> S_B[s_size-1] (last element, not touched)
        const T val_odd = (2 * gid + 1 < s_size - 1) ? S_B[2 * gid + 2 + s_size * c]
                                                     : S_B[s_size - 1 + s_size * c];

        B_pad_ptr[tid + BLOCKSIZE * c]                                      = val_even;
        B_pad_ptr[tid + BLOCKSIZE * c + NCOLS * BLOCKSIZE * (BLOCKDIM - 1)] = val_odd;
    }
}

template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, uint32_t NCOLS, typename T>
__global__ void
    scatter_S_B_to_B_pad_kernel(int m_pad, int n, const T* __restrict__ S_B, T* __restrict__ B_pad)
{
    const int num_blocks = (n - 1) / NCOLS + 1;
    const int s_size     = 2 * m_pad / BLOCKDIM;

    for(int batch = blockIdx.y; batch < num_blocks; batch += gridDim.y)
    {
        scatter_S_B_to_B_pad_device<BLOCKSIZE, BLOCKDIM, NCOLS>(
            m_pad, n, S_B + batch * NCOLS * s_size, B_pad + batch * NCOLS * m_pad);
    }
}

// template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, typename T>
// __device__ void backward_solve_device(
//     int m_pad, int n, const T* __restrict__ w, const T* __restrict__ v, T* __restrict__ rhs)
// {
//     const int tid = threadIdx.x;
//     const int bid = blockIdx.x;
//     const int gid = tid + BLOCKSIZE * bid;

//     const int nblocks = m_pad / BLOCKDIM;

//     if(gid >= nblocks)
//     {
//         return;
//     }

//     // backward solve (S * x = B_pad)
//     const T x1 = (gid >= 1) ? rhs[(m_pad / BLOCKDIM) * (BLOCKDIM - 1) + (gid - 1)] : static_cast<T>(0);
//     const T x2 = (gid < (m_pad / BLOCKDIM - 1)) ? rhs[gid + 1] : static_cast<T>(0);

//     for(int j = 1; j < BLOCKDIM - 1; j++)
//     {
//         rhs[(m_pad / BLOCKDIM) * j + gid] = rhs[(m_pad / BLOCKDIM) * j + gid]
//                                             - w[(m_pad / BLOCKDIM) * j + gid] * x1
//                                             - v[(m_pad / BLOCKDIM) * j + gid] * x2;
//     }
// }
// template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, uint32_t NCOLS, typename T>
// __device__ void backward_solve_device(
//     int m_pad, int n, const T* __restrict__ w, const T* __restrict__ v, T* __restrict__ B_pad)
// {
//     const int tid = threadIdx.x;
//     const int bid = blockIdx.x;
//     const int gid = tid + BLOCKSIZE * bid;

//     const int lid = gid % (m_pad / BLOCKDIM);
//     const int wid = gid / (m_pad / BLOCKDIM);

//     if(gid >= m_pad)
//     {
//         return;
//     }

//     // backward solve (S * x = B_pad)
//     const T x1
//         = (lid >= 1) ? B_pad[(m_pad / BLOCKDIM) * (BLOCKDIM - 1) + (lid - 1)] : static_cast<T>(0);
//     const T x2 = (lid < (m_pad / BLOCKDIM - 1)) ? B_pad[lid + 1] : static_cast<T>(0);

//     if(wid >= 1 && wid < BLOCKDIM - 1)
//     {
//         B_pad[(m_pad / BLOCKDIM) * wid + lid] = B_pad[(m_pad / BLOCKDIM) * wid + lid]
//                                                 - w[(m_pad / BLOCKDIM) * wid + lid] * x1
//                                                 - v[(m_pad / BLOCKDIM) * wid + lid] * x2;
//     }
// }
// template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, uint32_t NCOLS, typename T>
// __global__ void backward_solve_kernel(
//     int m_pad, int n, const T* __restrict__ w, const T* __restrict__ v, T* __restrict__ B_pad)
// {
//     const int num_blocks = (n - 1) / NCOLS + 1;

//     for(int batch = blockIdx.y; batch < num_blocks; batch += gridDim.y)
//     {
//         backward_solve_device<BLOCKSIZE, BLOCKDIM, NCOLS>(m_pad, n, w, v, B_pad + batch * NCOLS * m_pad);
//     }
// }

template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, uint32_t NCOLS, typename T>
__device__ void backward_solve_device(
    int m_pad, int n, const T* __restrict__ w, const T* __restrict__ v, T* __restrict__ rhs)
{
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = tid + BLOCKSIZE * bid;

    const int nblocks = m_pad / BLOCKDIM;

    if(gid >= nblocks)
    {
        return;
    }

    const T* w_ptr   = w + bid * BLOCKSIZE * BLOCKDIM;
    const T* v_ptr   = v + bid * BLOCKSIZE * BLOCKDIM;
    T*       rhs_ptr = rhs + bid * BLOCKSIZE * BLOCKDIM * NCOLS;

    T* rhs_ptr_prev = (bid >= 1) ? rhs + (bid - 1) * BLOCKSIZE * BLOCKDIM * NCOLS : nullptr;
    T* rhs_ptr_next
        = (bid < gridDim.x - 1) ? rhs + (bid + 1) * BLOCKSIZE * BLOCKDIM * NCOLS : nullptr;

    for(int c = 0; c < NCOLS; c++)
    {
        // backward solve (S * x = B_pad)
        const T x1_boundary = (bid >= 1 && tid == 0)
                                  ? rhs_ptr_prev[NCOLS * BLOCKSIZE * (BLOCKDIM - 1)
                                                 + BLOCKSIZE * c + (BLOCKSIZE - 1)]
                                  : static_cast<T>(0);
        const T x2_boundary = (bid < gridDim.x - 1 && tid == (BLOCKSIZE - 1))
                                  ? rhs_ptr_next[BLOCKSIZE * c]
                                  : static_cast<T>(0);

        const T x1 = (tid >= 1) ? rhs_ptr[NCOLS * BLOCKSIZE * (BLOCKDIM - 1) + (tid - 1) + BLOCKSIZE * c]
                                : x1_boundary;
        const T x2 = (tid < (BLOCKSIZE - 1)) ? rhs_ptr[tid + 1 + BLOCKSIZE * c] : x2_boundary;

        for(int j = 1; j < BLOCKDIM - 1; j++)
        {
            rhs_ptr[NCOLS * BLOCKSIZE * j + tid + BLOCKSIZE * c]
                = rhs_ptr[NCOLS * BLOCKSIZE * j + tid + BLOCKSIZE * c] - w_ptr[BLOCKSIZE * j + tid] * x1
                  - v_ptr[BLOCKSIZE * j + tid] * x2;
        }
    }
}

template <uint32_t BLOCKSIZE, uint32_t BLOCKDIM, uint32_t NCOLS, typename T>
__global__ void backward_solve_kernel(
    int m_pad, int n, const T* __restrict__ w, const T* __restrict__ v, T* __restrict__ B_pad)
{
    const int num_blocks = (n - 1) / NCOLS + 1;

    for(int batch = blockIdx.y; batch < num_blocks; batch += gridDim.y)
    {
        backward_solve_device<BLOCKSIZE, BLOCKDIM, NCOLS>(
            m_pad, n, w, v, B_pad + batch * NCOLS * m_pad);
    }
}

#endif // TRIDIAGONAL_SPIKE_KERNELS_H
