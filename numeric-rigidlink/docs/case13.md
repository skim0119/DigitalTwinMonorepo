# Case 13 starting parameters

[Case 13](../configs/case13.json) and [arm-v2](../configs/fitted/arm-v2-120826.json)
preserve parameter estimates from earlier rotational fits. Both have
`fit.status = initialization_only_requires_refit`. Historical scores describe
the previous equations. They cannot establish accuracy for Newton.

The measured geometry sets mass and rotational inertia. The force model uses
D6 joint coordinates, with Maxwell stiffnesses in Pa derived from the former
ratios and equilibrium modulus. Damping includes the joint coefficient plus
the product of the damping time and joint stiffness. The angular law includes
yield, softening, load-dependent tendon gains, presliding resistance and
fold resistance. Gravity enters through Newton dynamics.

Follow the [fit example](../README.md#fit-and-evaluate) and reserve separate
recordings for evaluation. Fit coordinates are positive and searched in log
space. Their order is Young's modulus, each Maxwell stiffness and time pair,
plastic rate, bend yield angle and six tendon gains. Fractional fits use the
coefficient and order in place of Maxwell pairs. Inactive terms are skipped.
Optional `fit.initial` and `fit.bounds` use physical units in that order.

The [recording loader](../fitting/arm_v2_data.py) registers the preload pose
and marker mounts once per recording. The fitter averages scaled errors
over markers and runs, using the recording masks and requested tip weights.
Review independent full-length replays and timestep sensitivity before using
a new fit in the manuscript or controller.
