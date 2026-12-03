#ifdef LOCAL
#include "/Users/msun/rehs2026/cuest/fake_cuda_headers/cuda_runtime.h"
#include "/Users/msun/rehs2026/cuest/libcuest-headers/include/cuest.h"
#else
#include <cuda_runtime.h>
#include <cuest.h>
#endif

#include "helper_status.h"
#include "helper_workspace.h"

#include "cuest_funcs.h"
#include "quick_cuest.h"
#include "util.h"

static void
init_fnl (int32_t fnl, double *hyb_coeff, double *lrc_x_frac, double *lrc_x_w)
{
    // SOURCE: ORCA docs: https://www.faccts.de/docs/orca/6.0/manual/contents/detailed/model.html
    switch (fnl) {
        case CUEST_FUNCTIONAL_LCWPBE: // TODO: figure out correct libxc functional for this
            *hyb_coeff  = 0.0;
            *lrc_x_frac = 1.0;
            *lrc_x_w    = 0.4;
            break;
        case CUEST_FUNCTIONAL_LCWPBEH: // TODO: figure out correct libxc functional for this
            *hyb_coeff  = 0.25;
            *lrc_x_frac = 0.75;
            *lrc_x_w    = 0.4;
            break;
        case CUEST_FUNCTIONAL_WB97X:
            *hyb_coeff  = 0.157706;
            *lrc_x_frac = 0.842294;
            *lrc_x_w    = 0.3;
            break;
        case CUEST_FUNCTIONAL_WB97XV:
            *hyb_coeff  = 0.167;
            *lrc_x_frac = 0.833;
            *lrc_x_w    = 0.3;
            break;
        case CUEST_FUNCTIONAL_WB97MV:
            *hyb_coeff  = 0.15;
            *lrc_x_frac = 0.85;
            *lrc_x_w    = 0.3;
            break;
        case CUEST_FUNCTIONAL_CAMB3LYP:
            *hyb_coeff  = 0.19;
            *lrc_x_frac = 0.46;
            *lrc_x_w    = 0.33;
            break;
        case CUEST_FUNCTIONAL_HSE06:
            *hyb_coeff  = 0.25;
            *lrc_x_frac = -0.25;
            *lrc_x_w    = 0.11;
            break;
    }

        // hyb_coeff -= lrc_x_frac;

#ifdef CUESTDEBUG
    DEBUGLOG ("-------- Functional Info --------\n");
    DEBUGLOG ("hyb_coeff  = %f\n", hyb_coeff);
    DEBUGLOG ("lrc_x_frac = %f\n", lrc_x_frac);
    DEBUGLOG ("lrc_x_w    = %f\n", lrc_x_w);
    DEBUGLOG ("---------------------------------\n");
#endif
}

void
cuest_init_eri_int_plan (double hyb_coeff, int32_t fnl)
{
    cuestHandle_t               handle    = quick_cuest_struct.handle;
    cuestWorkspaceDescriptor_t *tmpWD     = quick_cuest_struct.tmpWD;
    cuestWorkspaceDescriptor_t *persistWD = quick_cuest_struct.persistWD;

    double lrc_x_frac = 0, lrc_x_w = 0;
    init_fnl (fnl, &hyb_coeff, &lrc_x_frac, &lrc_x_w);

    void *par;
    if (quick_cuest_struct.direct) {
        checkCuestErrors (cuestParametersCreate (CUEST_DIRECTINTPLAN_PARAMETERS, &par));

        checkCuestErrors (cuestParametersConfigure (
            CUEST_DIRECTINTPLAN_PARAMETERS, par, CUEST_DIRECTINTPLAN_PARAMETERS_EXCHANGE_FRACTION,
            &hyb_coeff, sizeof (double)));
        checkCuestErrors (cuestParametersConfigure (
            CUEST_DIRECTINTPLAN_PARAMETERS, par,
            CUEST_DIRECTINTPLAN_PARAMETERS_LRC_EXCHANGE_FRACTION, &lrc_x_frac, sizeof (double)));
        checkCuestErrors (cuestParametersConfigure (
            CUEST_DIRECTINTPLAN_PARAMETERS, par, CUEST_DIRECTINTPLAN_PARAMETERS_LRC_EXCHANGE_OMEGA,
            &lrc_x_w, sizeof (double)));

        checkCuestErrors (cuestDirectIntPlanCreateWorkspaceQuery (
            handle, quick_cuest_struct.basis, quick_cuest_struct.AOPairList, par, persistWD, tmpWD,
            &quick_cuest_struct.eriIntPlan));

        MEMLOG ("Direct Integral Plan");
        quick_cuest_struct.eriIntPlanWorkspace = allocateWorkspace (persistWD);
        cuestWorkspace_t *tmpwksp              = allocateWorkspace (tmpWD);
        checkCuestErrors (cuestDirectIntPlanCreate (
            handle, quick_cuest_struct.basis, quick_cuest_struct.AOPairList, par,
            quick_cuest_struct.eriIntPlanWorkspace, tmpwksp, &quick_cuest_struct.eriIntPlan));

        checkCuestErrors (cuestParametersDestroy (CUEST_DIRECTINTPLAN_PARAMETERS, par));
        freeWorkspace (tmpwksp);
    } else {
        checkCuestErrors (cuestParametersCreate (CUEST_DFINTPLAN_PARAMETERS, &par));

        checkCuestErrors (cuestParametersConfigure (CUEST_DFINTPLAN_PARAMETERS, par,
                                                    CUEST_DFINTPLAN_PARAMETERS_EXCHANGE_FRACTION,
                                                    &hyb_coeff, sizeof (double)));
        checkCuestErrors (cuestParametersConfigure (
            CUEST_DFINTPLAN_PARAMETERS, par, CUEST_DFINTPLAN_PARAMETERS_LRC_EXCHANGE_FRACTION,
            &lrc_x_frac, sizeof (double)));
        checkCuestErrors (cuestParametersConfigure (CUEST_DFINTPLAN_PARAMETERS, par,
                                                    CUEST_DFINTPLAN_PARAMETERS_LRC_EXCHANGE_OMEGA,
                                                    &lrc_x_w, sizeof (double)));

        checkCuestErrors (cuestDFIntPlanCreateWorkspaceQuery (
            handle, quick_cuest_struct.basis, quick_cuest_struct.auxBasis,
            quick_cuest_struct.AOPairList, par, persistWD, tmpWD, &quick_cuest_struct.eriIntPlan));

        MEMLOG ("Density Fit Integral Plan");
        quick_cuest_struct.eriIntPlanWorkspace = allocateWorkspace (persistWD);
        cuestWorkspace_t *tmpwksp              = allocateWorkspace (tmpWD);
        checkCuestErrors (cuestDFIntPlanCreate (
            handle, quick_cuest_struct.basis, quick_cuest_struct.auxBasis,
            quick_cuest_struct.AOPairList, par, quick_cuest_struct.eriIntPlanWorkspace, tmpwksp,
            &quick_cuest_struct.eriIntPlan));

        checkCuestErrors (cuestParametersDestroy (CUEST_DFINTPLAN_PARAMETERS, par));
        freeWorkspace (tmpwksp);
    }
}

void
cuest_deinit_eri_int_plan ()
{
    if (quick_cuest_struct.direct) {
        checkCuestErrors (cuestDirectIntPlanDestroy (quick_cuest_struct.eriIntPlan));
    } else {
        checkCuestErrors (cuestDFIntPlanDestroy (quick_cuest_struct.eriIntPlan));
    }

    freeWorkspace (quick_cuest_struct.eriIntPlanWorkspace);
}
