#ifdef LOCAL
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "/Users/msun/rehs2026/cuest/fake_cuda_headers/cuda_runtime.h"
#include "/Users/msun/rehs2026/cuest/libcuest-headers/include/cuest.h"

#include "cuest_funcs.h"
#include "helper_status.h"
#include "helper_workspace.h"
#include "quick_cuest.h"
#include "util.h"

#define OSHELL
#endif

void
#ifdef OSHELL
cuest_init_oshell_JK_grad (int64_t dev_buf_siz)
#else
cuest_init_cshell_JK_grad (int64_t dev_buf_siz)
#endif
{
    cuestHandle_t               handle = quick_cuest_struct.handle;
    cuestWorkspaceDescriptor_t *tmpWD  = quick_cuest_struct.tmpWD;
    uint64_t                    natom  = quick_cuest_data.natom;

    cuestWorkspaceDescriptor_t *vbs;
    if (quick_cuest_struct.direct) {
        checkCuestErrors (cuestParametersCreate (CUEST_DIRECTCOULOMBDERIVATIVECOMPUTE_PARAMETERS,
                                                 &quick_cuest_grad_mem.J_par));
        checkCuestErrors (
            cuestParametersCreate (CUEST_DIRECTSYMMETRICEXCHANGEDERIVATIVECOMPUTE_PARAMETERS,
                                   &quick_cuest_grad_mem.K_par));
    } else {
        vbs                          = malloc (sizeof (cuestWorkspaceDescriptor_t));
        vbs->hostBufferSizeInBytes   = 0;
        vbs->deviceBufferSizeInBytes = dev_buf_siz;
        quick_cuest_grad_mem.JK_vbs  = vbs;

        checkCuestErrors (cuestParametersCreate (CUEST_DFSYMMETRICDERIVATIVECOMPUTE_PARAMETERS,
                                                 &quick_cuest_grad_mem.JK_par));
    }

#ifdef OSHELL
    if (quick_cuest_struct.direct) {
        checkCuestErrors (cuestDirectCoulombDerivativeComputeWorkspaceQuery (
            handle, quick_cuest_struct.eriIntPlan, quick_cuest_grad_mem.J_par, tmpWD, 1, NULL,
            quick_cuest_grad_mem.d_grad));
        quick_cuest_grad_mem.J_wksp = allocateWorkspace (tmpWD);

        checkCuestErrors (cuestDirectSymmetricExchangeDerivativeComputeWorkspaceQuery (
            handle, quick_cuest_struct.eriIntPlan, quick_cuest_grad_mem.K_par, tmpWD, 2, NULL,
            NULL));
        quick_cuest_grad_mem.K_wksp = allocateWorkspace (tmpWD);
    } else {
        uint64_t *nocc_arr = malloc (2 * sizeof (uint64_t));
        nocc_arr[0]        = quick_cuest_data.nocc;
        nocc_arr[1]        = quick_cuest_data.noccb;

        checkCuestErrors (cuestDFSymmetricDerivativeComputeWorkspaceQuery (
            handle, quick_cuest_struct.eriIntPlan, quick_cuest_grad_mem.JK_par, vbs, tmpWD, 0.5,
            NULL, -0.5, 2, nocc_arr, NULL, quick_cuest_grad_mem.d_grad));

        quick_cuest_grad_mem.JK_wksp = allocateWorkspace (tmpWD);

        free (nocc_arr);
    }
#else
    if (quick_cuest_struct.direct) {
        checkCuestErrors (cuestDirectCoulombDerivativeComputeWorkspaceQuery (
            handle, quick_cuest_struct.eriIntPlan, quick_cuest_grad_mem.J_par, tmpWD, 1, NULL,
            NULL));
        quick_cuest_grad_mem.J_wksp = allocateWorkspace (tmpWD);

        checkCuestErrors (cuestDirectSymmetricExchangeDerivativeComputeWorkspaceQuery (
            handle, quick_cuest_struct.eriIntPlan, quick_cuest_grad_mem.K_par, tmpWD, 1, NULL,
            NULL));
        quick_cuest_grad_mem.K_wksp = allocateWorkspace (tmpWD);
    } else {
        checkCuestErrors (cuestDFSymmetricDerivativeComputeWorkspaceQuery (
            handle, quick_cuest_struct.eriIntPlan, quick_cuest_grad_mem.JK_par, vbs, tmpWD, 0.5,
            NULL, -1.0, 1, &quick_cuest_data.nocc, NULL, quick_cuest_grad_mem.d_grad));
        quick_cuest_grad_mem.JK_wksp = allocateWorkspace (tmpWD);
    }
#endif

    MEMLOG_TMPWD (quick_cuest_struct.direct ? "Direct JK Gradient" : "DF JK Gradient");
}

void
#ifdef OSHELL
cuest_get_oshell_JK_df_grad (double *grad, double *P, double *C, double *Cb)
#else
cuest_get_cshell_JK_df_grad (double *grad, double *P, double *C)
#endif
{
    cuestHandle_t               handle    = quick_cuest_struct.handle;
    cuestWorkspaceDescriptor_t *persistWD = quick_cuest_struct.persistWD;
    cuestAOBasis_t              basis     = quick_cuest_struct.basis;
    uint64_t                    nbasis    = quick_cuest_data.nbasis;
    uint64_t                    natom     = quick_cuest_data.natom;
    uint64_t                    nocc      = quick_cuest_data.nocc;
#ifdef OSHELL
    uint64_t noccb = quick_cuest_data.noccb;
#endif

    const size_t grad_siz = 3 * natom * sizeof (double);
    const size_t grad_len = 3 * natom;
    const size_t d_P_siz  = nbasis * nbasis * sizeof (double);
    const size_t C_siz    = nocc * nbasis * sizeof (double);
    size_t       d_C_siz  = C_siz;
#ifdef OSHELL
    const size_t Cb_siz = noccb * nbasis * sizeof (double);
    d_C_siz += Cb_siz;
#endif

    void *d_P = quick_cuest_PC_buf.d_P[0];
    cudaMemcpyChecked (d_P, P, d_P_siz, cudaMemcpyHostToDevice);

    void *d_C;
    cudaMallocChecked (&d_C, d_C_siz);
    cudaMemcpyChecked (d_C, C, C_siz, cudaMemcpyHostToDevice);
#ifdef OSHELL
    cudaMemcpyChecked ((uint8_t *)d_C + C_siz, Cb, Cb_siz, cudaMemcpyHostToDevice);
#endif

#ifdef OSHELL
    uint64_t *nocc_arr = malloc (2 * sizeof (uint64_t));
    nocc_arr[0]        = nocc;
    nocc_arr[1]        = noccb;

    // 0.5 densityScale because QUICK already includes factor of 2 in P
    // -0.5 coefficientScale because alpha + beta
    checkCuestErrors (cuestDFSymmetricDerivativeCompute (
        handle, quick_cuest_struct.eriIntPlan, quick_cuest_grad_mem.JK_par,
        quick_cuest_grad_mem.JK_vbs, quick_cuest_grad_mem.JK_wksp, 0.5, d_P, -0.5, 2, nocc_arr, d_C,
        quick_cuest_grad_mem.d_grad));

    cudaMemcpyChecked (grad, quick_cuest_grad_mem.d_grad, grad_siz, cudaMemcpyDeviceToHost);

    free (nocc_arr);
    free_host_alloc (2 * sizeof (uint64_t));
#else
    // 0.5 densityScale because QUICK already includes factor of 2 in P
    checkCuestErrors (cuestDFSymmetricDerivativeCompute (
        handle, quick_cuest_struct.eriIntPlan, quick_cuest_grad_mem.JK_par,
        quick_cuest_grad_mem.JK_vbs, quick_cuest_grad_mem.JK_wksp, 0.5, d_P, -1.0, 1, &nocc, d_C,
        quick_cuest_grad_mem.d_grad));
    cudaMemcpyChecked (grad, quick_cuest_grad_mem.d_grad, grad_siz, cudaMemcpyDeviceToHost);
#endif

    cudaFreeChecked (d_C);
    free_dev_alloc (d_C_siz);
}

void
#ifdef OSHELL
cuest_get_oshell_JK_direct_grad (double *grad, double *P, double *Pb)
#else
cuest_get_cshell_JK_direct_grad (double *grad, double *P)
#endif
{
    cuestHandle_t               handle    = quick_cuest_struct.handle;
    cuestWorkspaceDescriptor_t *persistWD = quick_cuest_struct.persistWD;
    cuestAOBasis_t              basis     = quick_cuest_struct.basis;
    uint64_t                    nbasis    = quick_cuest_data.nbasis;
    uint64_t                    natom     = quick_cuest_data.natom;

    const size_t grad_siz = 3 * natom * sizeof (double);
    const size_t grad_len = 3 * natom;
    const size_t P_siz    = nbasis * nbasis * sizeof (double);

#ifdef OSHELL
    double *Pab = malloc (P_siz);
    for (size_t i = 0, end = nbasis * nbasis; i < end; ++i)
        Pab[i] = P[i] + Pb[i];
#endif

    void *d_P;
#ifdef OSHELL
    // d_P initially contains Pab with Pb after
    cudaMallocChecked (&d_P, P_siz * 2);
    cudaMemcpyChecked (d_P, Pab, P_siz, cudaMemcpyHostToDevice);
    cudaMemcpyChecked ((uint8_t *)d_P + P_siz, Pb, P_siz, cudaMemcpyHostToDevice);
#else
    d_P = quick_cuest_PC_buf.d_P[0];
    cudaMemcpyChecked (d_P, P, P_siz, cudaMemcpyHostToDevice);
#endif

    double *gradtmp = malloc (grad_siz);
    void   *d_2grad;
#ifdef OSHELL
    cudaMallocChecked (&d_2grad, grad_siz * 2);
#endif

    checkCuestErrors (cuestDirectCoulombDerivativeCompute (
        handle, quick_cuest_struct.eriIntPlan, quick_cuest_grad_mem.J_par,
        quick_cuest_grad_mem.J_wksp, 1, d_P, quick_cuest_grad_mem.d_grad));

    // add coulomb gradient of Pa+Pb with 0.5 scaling
    cudaMemcpyChecked (grad, quick_cuest_grad_mem.d_grad, grad_siz, cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < grad_len; ++i)
        grad[i] *= 0.5;

#ifdef OSHELL
    cudaMemcpyChecked (d_P, P, P_siz, cudaMemcpyHostToDevice);

    checkCuestErrors (cuestDirectSymmetricExchangeDerivativeCompute (
        handle, quick_cuest_struct.eriIntPlan, quick_cuest_grad_mem.K_par,
        quick_cuest_grad_mem.K_wksp, 2, d_P, d_2grad));

    // divide by 4/2=8 because P=2CC^T, not CC^T
    cudaMemcpyChecked (gradtmp, d_2grad, grad_siz, cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < grad_len; ++i)
        grad[i] -= gradtmp[i] / 8;

    cudaMemcpyChecked (gradtmp, (uint8_t *)d_2grad + grad_siz, grad_siz, cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < grad_len; ++i)
        grad[i] -= gradtmp[i] / 8;

    free (gradtmp);
    cudaFreeChecked (d_2grad);
    free_host_alloc (grad_siz);
    free_dev_alloc (grad_siz * 2);
#else
    checkCuestErrors (cuestDirectSymmetricExchangeDerivativeCompute (
        handle, quick_cuest_struct.eriIntPlan, quick_cuest_grad_mem.K_par,
        quick_cuest_grad_mem.K_wksp, 1, d_P, quick_cuest_grad_mem.d_grad));

    cudaMemcpyChecked (gradtmp, quick_cuest_grad_mem.d_grad, grad_siz, cudaMemcpyDeviceToHost);
    // divide by 4 because P=2CC^T, not CC^T
    for (size_t i = 0; i < grad_len; ++i)
        grad[i] -= gradtmp[i] / 4;

    free (gradtmp);
    free_host_alloc (grad_siz);
#endif

#ifdef OSHELL
    free (Pab);
    cudaFreeChecked (d_P);
    free_host_alloc (P_siz);
    free_dev_alloc (P_siz);
#endif
}
