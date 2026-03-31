import calib_sets as sets
import deampy.plots.histogram as hist
import deampy.plots.sample_paths as path
from calib_src.classes import CalibratedModel


def run_calibrated_model(method):

    # initialize a calibrated model
    calibrated_model = CalibratedModel(calib_method=method, dict_prior_ranges=sets.PRIOR_RANGE)
    # simulate the calibrated model
    calibrated_model.simulate(num_of_simulated_cohorts=sets.NUM_SIM_COHORTS,
                              cohort_size=sets.SIM_POP_SIZE,
                              time_steps=sets.TIME_STEPS)

    # plot the sample paths
    path.plot_sample_paths(
        sample_paths=calibrated_model.multiCohorts.multiCohortOutcomes.survivalCurves,
        title='Survival Curves',
        x_label='Time-Step (Year)',
        y_label='Number Survived',
        transparency=0.25,
        x_range=(0, 100),
        file_name='figs/calibrated/survival_curves_{}.png'.format(method))

    # plot the histogram of mean survival time
    hist.plot_histogram(
        data=calibrated_model.multiCohorts.multiCohortOutcomes.meanSurvivalTimes,
        title='Histogram of Mean Survival Time',
        x_label='Mean Survival Time (Year)',
        y_label='Count',
        x_range=[0, 25],
        bin_width=0.5,
        file_name='figs/calibrated/survival_times_{}.png'.format(method))


    # report mean and projection interval
    print('Mean survival time and {:.{prec}%} projection interval:'.format(1 - sets.ALPHA, prec=0),
          calibrated_model.get_mean_survival_time_proj_interval(alpha=sets.ALPHA))


if __name__ == "__main__":
    # run the calibrated model with the specified method

    run_calibrated_model(method='random')
    run_calibrated_model(method='mcmc')

