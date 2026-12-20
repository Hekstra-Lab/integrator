from integrator.configs import DirichletParams, GammaParams
from integrator.data_loaders import (
    PolychromaticDataModule,
    RaggedShoeboxDataModule,
    RotationDataModule,
)
from integrator.model.distributions import (
    BackgroundPlaneSurrogate,
    ControlMeshProfileSurrogate,
    DirichletDistribution,
    FixedBasisProfileSurrogate,
    GammaDistributionRepamA,
    GammaDistributionRepamB,
    GammaDistributionRepamE,
    GeometricProfileSurrogate,
    StreakBaseProfileSurrogate,
    StreakMixtureProfileSurrogate,
    StreakKMixProfileSurrogate,
    StreakKMixT0ProfileSurrogate,
    StreakKMixCometProfileSurrogate,
    StreakKMixPoseProfileSurrogate,
    StreakKMixV2GeomPriorSurrogate,
    StreakKMixV2ProfileSurrogate,
    HellingerBasisProfileSurrogate,
    MixtureGaussianProfileSurrogate,
    NanoBraggProfileSurrogate,
    PhysicalProfileSurrogate,
    ProfileSurrogate,
    RaggedLogisticNormalSurrogate,
    ShapeletProfileSurrogate,
    ShiftedBasisProfileSurrogate,
    SteerableProfileSurrogate,
    TuckerBasisProfileSurrogate,
    build_gamma,
)
from integrator.model.distributions.learned_geom_prior import GMMGeomPriorSurrogate, LearnedBasisGeomPriorSurrogate
from integrator.model.distributions.streak_pose_context import (
    StreakPoseAttentionProfile,
    StreakPoseGPProfile,
    StreakPoseGraphProfile,
    StreakPoseSetPoolProfile,
)
from integrator.model.distributions.streak_pose_profile import (
    StreakPoseProfile3D,
    StreakPoseProfile3DParametric,
    StreakPoseProfile3DStable,
    StreakPoseProfile3DStrong,
    StreakPoseProfileSurrogate,
    StreakPoseImageProfile,
    StreakPoseResidualProfile,
)
from integrator.model.distributions.quasiconformal_profile import (
    QuasiconformalProfileSurrogate,
)
from integrator.model.encoders import (
    IntensityEncoder,
    ProfileEncoder,
    RaggedIntensityEncoder,
    RaggedShoeboxEncoder,
    SummaryStatsEncoder,
)
from integrator.model.integrators import (
    HierarchicalIntegrator,
    HierarchicalIntegrator2Enc,
    HierarchicalIntegrator3Enc,
    HierarchicalIntegrator3EncIB,
    RaggedHierarchicalIntegrator,
    SVAEHybridIntegrator,
    SVAEIntegrator,
)
from integrator.model.integrators.svae_gate_integrators import (
    SVAEBackgroundIntegrator,
    SVAECalibIntegrator,
    SVAEConjugateIntegrator,
)
from integrator.model.integrators.svae_collapsed_integrator import (
    SVAECollapsedIntegrator,
    SVAECollapsedQPIntegrator,
)
from integrator.model.integrators.svae_per_sample_integrator import SVAEPerSampleIntegrator
from integrator.model.integrators.svae_refinement_integrator import (
    SVAERefinementIntegrator,
)
from integrator.model.loss import (
    AmplitudeWilsonLoss,
    GlobalPriorLoss,
    MonochromaticWilsonLoss,
    PolychromaticWilsonBgMapLoss,
    PolychromaticWilsonEBLoss,
    PolychromaticWilsonLoss,
    RefinementLoss,
)
from integrator.model.scaling import (
    AmortizedMergingIntegrator,
    ConjugateIntegrator,
    ConjugateMergingIntegrator,
    DeepSetsMergingIntegrator,
    HierarchicalScalingIntegrator,
    HierarchicalSVAEIntegrator,
    MergingIntegrator,
    RefinementIntegrator,
    ScalingIntegrator,
    SFCRefinementIntegrator,
    SVAEDifferenceMergingIntegrator,
    SVAEMergingIntegrator,
    VariationalRefinementIntegrator,
)
from integrator.model.scaling import (
    SVAEIntegrator as ScalingSVAEIntegrator,
)
from integrator.model.scaling.svae_merging_bg_gate import (
    SVAEMergingBgGateIntegrator,
)
from integrator.model.scaling.svae_merging_gig import (
    SVAEMergingGIGIntegrator,
)
from integrator.model.scaling.svae_merging_lorentz_d2 import (
    SVAEMergingLorentzD2Integrator,
)
from integrator.model.scaling.svae_merging_harmonic import (
    SVAEMergingLorentzD2HarmonicIntegrator,
)
from integrator.model.scaling.svae_merging_careless_scale import (
    SVAEMergingCarelessScaleIntegrator,
    SVAEMergingCarelessScaleLogIntegrator,
)
from integrator.model.scaling.svae_merging_scale_prior import (
    SVAEMergingScalePriorIntegrator,
)
from integrator.model.scaling.svae_merging_stochastic_scale import (
    SVAEMergingStochasticScaleIntegrator,
)
from integrator.model.scaling.svae_merging_refinement import (
    SVAEMergingRefinementIntegrator,
)
from integrator.model.scaling.svae_pixel_refinement import (
    SVAEPixelRefinementIntegrator,
)
from integrator.model.scaling.svae_pixel_scale_feedback import SVAEPixelScaleFeedbackIntegrator
from integrator.model.scaling.svae_pixel_collapsed_refinement import (
    SVAEPixelCollapsedRefinementIntegrator,
)

REGISTRY = {
    "encoders": {
        "profile_encoder": ProfileEncoder,
        "summary_stats_encoder": SummaryStatsEncoder,
        "intensity_encoder": IntensityEncoder,
        "ragged_shoebox_encoder": RaggedShoeboxEncoder,
        "ragged_intensity_encoder": RaggedIntensityEncoder,
    },
    "loss": {
        "global_prior": GlobalPriorLoss,
        "monochromatic_wilson": MonochromaticWilsonLoss,
        "amplitude_wilson": AmplitudeWilsonLoss,
        "polychromatic_wilson": PolychromaticWilsonLoss,
        "polychromatic_wilson_bgmap": PolychromaticWilsonBgMapLoss,
        "polychromatic_wilson_eb": PolychromaticWilsonEBLoss,
        "refinement": RefinementLoss,
    },
    "integrator": {
        "hierarchical": HierarchicalIntegrator,
        "hierarchical_2enc": HierarchicalIntegrator2Enc,
        "hierarchical_3enc": HierarchicalIntegrator3Enc,
        "hierarchical_3enc_ib": HierarchicalIntegrator3EncIB,
        "ragged_hierarchical": RaggedHierarchicalIntegrator,
        "svae": SVAEIntegrator,
        "svae_hybrid": SVAEHybridIntegrator,
        # gate-construction variants; `svae` itself is untouched so every
        # run already on disk keeps the architecture it trained with
        "svae_conjugate": SVAEConjugateIntegrator,
        "svae_bg": SVAEBackgroundIntegrator,
        "svae_refinement": SVAERefinementIntegrator,
        "svae_calib": SVAECalibIntegrator,
        "svae_per_sample": SVAEPerSampleIntegrator,
        "svae_collapsed": SVAECollapsedIntegrator,
        # the same bound with the profile draws from the configured qp surrogate
        "svae_collapsed_qp": SVAECollapsedQPIntegrator,
        "scaling": ScalingIntegrator,
        "merging": MergingIntegrator,
        "deepsets_merging": DeepSetsMergingIntegrator,
        "amortized_merging": AmortizedMergingIntegrator,
        "conjugate_merging": ConjugateMergingIntegrator,
        "svae_merging": SVAEMergingIntegrator,
        # svae_merging with log s_i ~ N(mu_i, sd_i^2), careless's random scale, and the
        # entropy of q(log s) in the loss
        "svae_merging_stochastic_scale": SVAEMergingStochasticScaleIntegrator,
        "svae_merging_scale_prior": SVAEMergingScalePriorIntegrator,
        # svae_merging with careless's 10 x 32 scale network, linear or log output
        "svae_merging_careless_scale": SVAEMergingCarelessScaleIntegrator,
        "svae_merging_careless_scale_log": SVAEMergingCarelessScaleLogIntegrator,
        # svae_merging with svae_bg's computed responsibility instead of the learned gate
        "svae_merging_bg_gate": SVAEMergingBgGateIntegrator,
        # svae_merging_bg_gate with a per-observation Gamma random effect and a GIG merge
        "svae_merging_gig": SVAEMergingGIGIntegrator,
        # svae_merging with the Lorentz d^2 fixed in the scale and d removed from its MLP
        "svae_merging_lorentz_d2": SVAEMergingLorentzD2Integrator,
        # svae_merging_lorentz_d2 with each Laue spot's pixel rate a sum over the orders of its ray
        # in band, sum_k s(lam_k, d_k) I_{h_k} p + b; the signal split among orders by EM
        "svae_merging_lorentz_d2_harmonic": SVAEMergingLorentzD2HarmonicIntegrator,
        # svae_merging with the anomalous difference as an empirical-Bayes
        # latent (amortized-merging 5aab1f0e)
        "svae_difference_merging": SVAEDifferenceMergingIntegrator,
        # svae_merging plus atoms refined against its merged rb estimate at epoch
        # ends (design D3 of the svae_refinement audit)
        "svae_merging_refinement": SVAEMergingRefinementIntegrator,
        # svae_merging whose working reflections take their intensity from atoms
        # refined on the pixels: sigma_A prior (`latent`) or |F_c|^2 (`direct`)
        "svae_pixel_refinement": SVAEPixelRefinementIntegrator,
        # the atom step collapsed onto per-reflection likelihoods and solved at epoch
        # ends (D/Sigma by the free-set marginal, atoms by L-BFGS); network without feedback
        "svae_pixel_collapsed_refinement": SVAEPixelCollapsedRefinementIntegrator,
        "svae_pixel_scale_feedback": SVAEPixelScaleFeedbackIntegrator,
        "hierarchical_scaling": HierarchicalScalingIntegrator,
        "conjugate": ConjugateIntegrator,
        # the merging branch's variant, a different model that also
        # called itself SVAEIntegrator
        "svae_scaling": ScalingSVAEIntegrator,
        "hierarchical_svae": HierarchicalSVAEIntegrator,
        "refinement": RefinementIntegrator,
        "variational_refinement": VariationalRefinementIntegrator,
        "sfc_refinement": SFCRefinementIntegrator,
    },
    "surrogates": {
        # legacy per-variant names from the merging branch; the
        # preferred spelling is `gamma` with `reparameterization`
        "gammaA": GammaDistributionRepamA,
        "gammaB": GammaDistributionRepamB,
        "gammaE": GammaDistributionRepamE,
        "gamma": build_gamma,
        "dirichlet": DirichletDistribution,
        "learned_basis_profile": ProfileSurrogate,
        "hellinger_basis_profile": HellingerBasisProfileSurrogate,
        "tucker_basis_profile": TuckerBasisProfileSurrogate,
        "control_mesh_profile": ControlMeshProfileSurrogate,
        "mixture_gaussian_profile": MixtureGaussianProfileSurrogate,
        "steerable_profile": SteerableProfileSurrogate,
        "shifted_basis_profile": ShiftedBasisProfileSurrogate,
        "geometric_basis_profile": GeometricProfileSurrogate,
        "streak_base_profile": StreakBaseProfileSurrogate,
        "streak_mixture_profile": StreakMixtureProfileSurrogate,
        "streak_kmix_profile": StreakKMixProfileSurrogate,
        "streak_kmix_t0_profile": StreakKMixT0ProfileSurrogate,
        "streak_kmix_comet_profile": StreakKMixCometProfileSurrogate,
        "streak_kmix_pose_profile": StreakKMixPoseProfileSurrogate,
        "streak_pose_profile": StreakPoseProfileSurrogate,
        "streak_pose_residual_profile": StreakPoseResidualProfile,
        "streak_pose_image_profile": StreakPoseImageProfile,
        "streak_pose_setpool_profile": StreakPoseSetPoolProfile,
        "streak_pose_attention_profile": StreakPoseAttentionProfile,
        "streak_pose_graph_profile": StreakPoseGraphProfile,
        "streak_pose_gp_profile": StreakPoseGPProfile,
        "streak_pose_profile_3d": StreakPoseProfile3D,
        "streak_pose_profile_3d_stable": StreakPoseProfile3DStable,
        "streak_pose_profile_3d_strong": StreakPoseProfile3DStrong,
        "streak_pose_profile_3d_parametric": StreakPoseProfile3DParametric,
        "streak_kmix_v2_profile": StreakKMixV2ProfileSurrogate,
        "streak_kmix_v2_geom": StreakKMixV2GeomPriorSurrogate,
        "learned_basis_geom_prior_profile": LearnedBasisGeomPriorSurrogate,
        "gmm_geom_prior_profile": GMMGeomPriorSurrogate,
        "quasiconformal_profile": QuasiconformalProfileSurrogate,
        "fixed_basis_profile": FixedBasisProfileSurrogate,
        "shapelet_profile": ShapeletProfileSurrogate,
        "physical_profile": PhysicalProfileSurrogate,
        "nanobragg_profile": NanoBraggProfileSurrogate,
        "background_plane": BackgroundPlaneSurrogate,
        "ragged_learned_basis_profile": RaggedLogisticNormalSurrogate,
    },
    "data_loader": {
        "rotation_data": RotationDataModule,
        "polychromatic_data": PolychromaticDataModule,
        "ragged_data": RaggedShoeboxDataModule,
    },
    "priors": {
        "gamma": (GammaParams, ()),
        "dirichlet": (DirichletParams, ("concentration",)),
    },
}
