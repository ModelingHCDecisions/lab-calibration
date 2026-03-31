import calib_sets as sets
from calib_src.functions import calibrate_random_sampling, calibrate_mcmc, plot_posterior, plot_mcmc_trace


if __name__ == "__main__":

    # calibrate the model using random sampling
    calibrate_random_sampling(n_samples=sets.N_SAMPLES, dict_prior_ranges=sets.PRIOR_RANGE)
    # plot the posterior distributions
    plot_posterior(method='random', n_resamples=sets.N_SAMPLES, dict_prior_ranges=sets.PRIOR_RANGE)

    # calibrate the model using MCMC sampling
    calibrate_mcmc(n_samples=sets.N_SAMPLES, std_factor=sets.STD_Factor, dict_prior_ranges=sets.PRIOR_RANGE)
    plot_posterior(method='mcmc', n_resamples=sets.N_SAMPLES, dict_prior_ranges=sets.PRIOR_RANGE, weighted=True)
    plot_mcmc_trace(dict_prior_ranges=sets.PRIOR_RANGE)


# # effective sample size
# txtEff = 'Effective sample size: {:.1f}'.format(calibration.get_effective_sample_size())
# print(txtEff)
