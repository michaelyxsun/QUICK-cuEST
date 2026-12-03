#ifdef LOCAL // for lsp
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "/Users/msun/rehs2026/cuest/fake_cuda_headers/cuda_runtime.h"
#include "/Users/msun/rehs2026/cuest/libcuest-headers/include/cuest.h"

#include "helper_status.h"
#include "helper_workspace.h"
#include "quick_cuest.h"
#include "util.h"
#endif

void
#ifdef OSHELL
cuest_init_oshell_eri_K (int64_t devsiz)
#else
cuest_init_cshell_eri_K (int64_t devsiz)
#endif
{
    cuestWorkspaceDescriptor_t *tmpWD  = quick_cuest_struct.tmpWD;
    const uint64_t              nbasis = quick_cuest_data.nbasis;

    // allocate K device buffer
    const size_t d_K_siz = nbasis * nbasis * sizeof (double);
#ifdef OSHELL
    cudaMallocChecked (&quick_cuest_compute_mem.d_K, d_K_siz * (quick_cuest_struct.direct + 1));
#else
    cudaMallocChecked (&quick_cuest_compute_mem.d_K, d_K_siz);
#endif

    if (quick_cuest_struct.direct) {
        checkCuestErrors (cuestParametersCreate (CUEST_DIRECTSYMMETRICEXCHANGECOMPUTE_PARAMETERS,
                                                 &quick_cuest_compute_mem.K_par));
        checkCuestErrors (cuestDirectSymmetricExchangeComputeWorkspaceQuery (
            quick_cuest_struct.handle, quick_cuest_struct.eriIntPlan, quick_cuest_compute_mem.K_par,
            tmpWD, 1, NULL, quick_cuest_compute_mem.d_K));

        MEMLOG_TMPWD ("Direct Exchange Integral Compute");
    } else {
        checkCuestErrors (cuestParametersCreate (CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS,
                                                 &quick_cuest_compute_mem.K_par));

        cuestWorkspaceDescriptor_t *vbs = malloc (sizeof (cuestWorkspaceDescriptor_t));
        add_host_alloc (sizeof (cuestWorkspaceDescriptor_t));
        vbs->hostBufferSizeInBytes    = 0;
        vbs->deviceBufferSizeInBytes  = devsiz;
        quick_cuest_compute_mem.K_vbs = vbs;

        checkCuestErrors (cuestDFSymmetricExchangeComputeWorkspaceQuery (
            quick_cuest_struct.handle, quick_cuest_struct.eriIntPlan, quick_cuest_compute_mem.K_par,
            vbs, tmpWD,
            quick_cuest_data.nocc > quick_cuest_data.noccb ? quick_cuest_data.nocc
                                                           : quick_cuest_data.noccb,
            NULL, quick_cuest_compute_mem.d_K));

        MEMLOG_TMPWD ("DF Exchange Integral Compute");
    }

    quick_cuest_compute_mem.K_wksp = allocateWorkspace (tmpWD);
}

void
#ifdef OSHELL
cuest_deinit_oshell_eri_K ()
#else
cuest_deinit_cshell_eri_K ()
#endif
{
    const uint64_t nbasis = quick_cuest_data.nbasis;

    if (!quick_cuest_struct.direct) {
        free (quick_cuest_compute_mem.K_vbs);
        free_host_alloc (sizeof (cuestWorkspaceDescriptor_t));
    }

    freeWorkspace (quick_cuest_compute_mem.K_wksp);
    checkCuestErrors (cuestParametersDestroy (quick_cuest_struct.direct
                                                  ? CUEST_DIRECTSYMMETRICEXCHANGECOMPUTE_PARAMETERS
                                                  : CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS,
                                              quick_cuest_compute_mem.K_par));

    cudaFreeChecked (quick_cuest_compute_mem.d_K);
#ifdef OSHELL
    free_dev_alloc (nbasis * nbasis * sizeof (double) * (quick_cuest_struct.direct + 1));
#else
    free_dev_alloc (nbasis * nbasis * sizeof (double));
#endif
}

void
#ifdef OSHELL
cuest_get_oshell_eri_df_K (double *o, double *ob, double *C, double *Cb)
#else
cuest_get_cshell_eri_df_K (double *o, double *C)
#endif
{
    uint64_t nbasis = quick_cuest_data.nbasis;

    cuestHandle_t               handle = quick_cuest_struct.handle;
    cuestWorkspaceDescriptor_t *tmpWD  = quick_cuest_struct.tmpWD;
    cuestAOBasis_t              basis  = quick_cuest_struct.basis;

    void  *d_C     = quick_cuest_PC_buf.d_C[0];
    size_t d_C_siz = quick_cuest_PC_buf.C_siz;

    cudaMemcpyChecked (d_C, C, d_C_siz, cudaMemcpyHostToDevice);

    checkCuestErrors (cuestDFSymmetricExchangeCompute (
        handle, quick_cuest_struct.eriIntPlan, quick_cuest_compute_mem.K_par,
        quick_cuest_compute_mem.K_vbs, quick_cuest_compute_mem.K_wksp, quick_cuest_data.nocc, d_C,
        quick_cuest_compute_mem.d_K));

    cudaMemcpyChecked (o, quick_cuest_compute_mem.d_K, nbasis * nbasis * sizeof (double),
                       cudaMemcpyDeviceToHost);

#ifdef OSHELL
    cudaMemcpyChecked (d_C, Cb, d_C_siz, cudaMemcpyHostToDevice);

    checkCuestErrors (cuestDFSymmetricExchangeCompute (
        handle, quick_cuest_struct.eriIntPlan, quick_cuest_compute_mem.K_par,
        quick_cuest_compute_mem.K_vbs, quick_cuest_compute_mem.K_wksp, quick_cuest_data.noccb, d_C,
        quick_cuest_compute_mem.d_K));

    cudaMemcpyChecked (ob, quick_cuest_compute_mem.d_K, nbasis * nbasis * sizeof (double),
                       cudaMemcpyDeviceToHost);
#endif
}

void
#ifdef OSHELL
cuest_get_oshell_eri_direct_K (double *o, double *ob, double *P, double *Pb)
#else
cuest_get_cshell_eri_direct_K (double *o, double *P)
#endif
{
    uint64_t nbasis = quick_cuest_data.nbasis;

    cuestHandle_t               handle = quick_cuest_struct.handle;
    cuestWorkspaceDescriptor_t *tmpWD  = quick_cuest_struct.tmpWD;
    cuestAOBasis_t              basis  = quick_cuest_struct.basis;

    void  *d_P;
    size_t d_P_siz = quick_cuest_PC_buf.P_siz;

#ifdef OSHELL
    cudaMallocChecked (&d_P, d_P_siz * 2);
#else
    d_P = quick_cuest_PC_buf.d_P[0];
#endif
    cudaMemcpyChecked (d_P, P, d_P_siz, cudaMemcpyHostToDevice);
#ifdef OSHELL
    cudaMemcpyChecked ((uint8_t *)d_P + d_P_siz, Pb, d_P_siz, cudaMemcpyHostToDevice);
#endif

#ifdef OSHELL
    checkCuestErrors (cuestDirectSymmetricExchangeCompute (
        handle, quick_cuest_struct.eriIntPlan, quick_cuest_compute_mem.K_par,
        quick_cuest_compute_mem.K_wksp, 2, d_P, quick_cuest_compute_mem.d_K));
#else
    checkCuestErrors (cuestDirectSymmetricExchangeCompute (
        handle, quick_cuest_struct.eriIntPlan, quick_cuest_compute_mem.K_par,
        quick_cuest_compute_mem.K_wksp, 1, d_P, quick_cuest_compute_mem.d_K));
#endif

    const size_t osiz = nbasis * nbasis * sizeof (double);
    cudaMemcpyChecked (o, quick_cuest_compute_mem.d_K, osiz, cudaMemcpyDeviceToHost);
#ifdef OSHELL
    cudaMemcpyChecked (ob, (uint8_t *)quick_cuest_compute_mem.d_K + osiz, osiz,
                       cudaMemcpyDeviceToHost);
#endif

    const size_t olen = nbasis * nbasis;
    for (size_t i = 0; i < olen; ++i)
        o[i] *= 0.5;
#ifdef OSHELL
    for (size_t i = 0; i < olen; ++i)
        ob[i] *= 0.5;
#endif
}
