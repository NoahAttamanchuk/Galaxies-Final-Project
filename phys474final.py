import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import periodogram
from astropy.table import Table

star = Table.read("gd1-with-masks.fits")
phi1 = np.asarray(star["phi1"], dtype=float)
phi2 = np.asarray(star["phi2"], dtype=float)
track = np.asarray(star["stream_track_mask"], dtype=bool)
pm = np.asarray(star["pm_mask"], dtype=bool)
cmd = np.asarray(star["gi_cmd_mask"], dtype=bool)
allselected = track & pm & cmd

CMmask = allselected & np.isfinite(phi1)
NonCM = track & pm & np.isfinite(phi1)

edges = np.histogram_bin_edges(phi1[CMmask], bins = 40)
CMmask_count, _ = np.histogram(phi1[CMmask], bins = edges)
NonCM_count, _ = np.histogram(phi1[NonCM], bins = edges)

fig, ax = plt.subplots() # figure 1
ax.stairs(CMmask_count/CMmask_count.sum(), edges, label = "with all three cuts")
ax.stairs(NonCM_count/NonCM_count.sum(), edges, label = "Color-magnitude mask removed")
ax.set_xlabel(r"along-stream angle $\phi_1$ (degrees)")
ax.set_ylabel("Percentage of selected stars (per bin)")
ax.legend
fig.tight_layout
plt.show()

fig, ax = plt.subplots() # figure 2
ax.scatter(phi1[track], phi2[track], s=1, alpha = 0.15, label = "track mask")
ax.scatter(phi1[CMmask], phi2[CMmask], s=3, alpha = 0.60, label = "all three masks")
ax.set_xlabel(r"$\phi_1$ (degrees)")
ax.set_ylabel(r"$\phi_2$ (degrees)")
ax.legend
fig.tight_layout
plt.show()

area = (phi1 > -60) & (phi1 < -4) & (phi2 > -5) & (phi2 < 5)
x_track = phi1[area & track]
y_track = phi2[area & track]
track_x = []
track_y = []
for value in np.arange(-60, -4, 1.0):
    if len(y_track[(x_track >= value) & (x_track < value + 1)]):
        low, high = np.percentile(y_track[(x_track >= value) & (x_track < value + 1)], [2,98])
        track_x.append(value + 0.5)
        track_y.append((low + high)/2)

center_fit = np.polyfit(track_x, track_y, deg=2)
offset = phi2 - np.polyval(center_fit, phi1)
on = area & (np.abs(offset) < 1.5)
off_lower = area & (offset > -3.5) & (offset < -2.0)
off_upper = area & (offset > 2.0) & (offset < 3.5)
fig, ax = plt.subplots()
for mask, label in [(on, "On stream"),(off_lower, "Lower off-stream"), (off_upper, "Upper off-stream")]:
    ax.scatter(phi1[mask & pm], phi2[mask & pm], s=2, alpha=0.35, label=label)

ax.set_xlabel(r"$\phi_1$ (degrees)")
ax.set_ylabel(r"$\phi_2$ (degrees)")
ax.legend(loc="upper right")
fig.tight_layout()
plt.show()

edges_backg = np.arange(-59, -3, 2)  
center = (edges_backg[:-1] + edges_backg[1:]) / 2

def count(mask):
    return np.histogram(phi1[mask], bins=edges_backg)[0]

def background_count(keep):
    n_on = count(on & keep)
    n_lower = count(off_lower & keep)
    n_upper = count(off_upper & keep)
    n_backg = n_lower + n_upper
    net = n_on - n_backg
    sigma = np.sqrt(n_on + n_backg)
    return n_on, n_lower, n_upper, net, sigma
fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 6))

for ax, keep, label in [(axes[0], pm & cmd, "With colour–magnitude cut"),(axes[1], pm, "Without colour–magnitude cut")]:
    n_on, n_lower, n_upper, net, sigma = background_count(keep)
    ax.stairs(net, edges_backg, color="black", linewidth=1.8, label="Both off-streams (combined)")
    ax.plot(center, n_on - (2 * n_lower), "o--", ms=3, label="Lower off-stream")
    ax.plot(center, n_on - (2 * n_upper), "s--", ms=3, label="Upper off-stream")
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set_ylabel("Stars per bin")
    ax.set_title(label)
    ax.legend(loc="upper left")
axes[-1].set_xlabel(r"Along-stream angle $\phi_1$ (degrees)")
fig.tight_layout()
plt.show()

edges_backg = np.arange(-60, -3, 2)
center = (edges_backg[:-1] + edges_backg[1:]) / 2
bin_width = edges_backg[1] - edges_backg[0]
twomasks = pm & cmd
n_on, n_lower, n_upper, net, sigma = background_count(twomasks)
arm = (edges_backg[:-1] >= -34) & (edges_backg[1:] <= -4)
x = center[arm]
density = net[arm] / bin_width 
density_error = sigma[arm] / bin_width

def fit_density_profile(density, density_error, label):
    smooth = np.polynomial.Polynomial.fit(x, density, deg=3, w=1 / density_error)
    reference = smooth(x)
    contrast = density / reference - 1
    contrast_error = density_error / reference
    return smooth, reference, contrast, contrast_error
smooth, reference, contrast, contrast_error = fit_density_profile(density, density_error, "With colour–magnitude cut")

x_plot = np.linspace(x.min(), x.max(), 300)
fig, ax = plt.subplots()
ax.errorbar(x, density, yerr=density_error, fmt="o", label="Background-subtracted density")
ax.plot(x_plot, smooth(x_plot), color="black", label="Cubic reference curve")
ax.set_xlabel(r"Along-stream angle $\phi_1$ (degrees)")
ax.set_ylabel("Stars per degree")
ax.legend(loc="upper left")
fig.tight_layout()
fig, ax = plt.subplots()
ax.errorbar(x, contrast, yerr=contrast_error, fmt="o",label="With colour–magnitude cut")
ax.axhline(0, color="black", linestyle="--", label="Smooth reference")
ax.set_xlabel(r"Along-stream angle $\phi_1$ (degrees)")
ax.set_ylabel(r"Density contrast $\delta$")
ax.legend(loc="upper left")
fig.tight_layout()
plt.show()

contrast_cmd = contrast.copy()
contrast_cmd_error = contrast_error.copy()
n_on_without, n_lower_without, n_upper_without, net_without, sigma_without = background_count(pm)
density_without = net_without[arm] / bin_width
density_error_without = sigma_without[arm] / bin_width
smooth_without, reference_without, contrast_no_cmd, contrast_no_cmd_error = fit_density_profile(density_without, density_error_without, "Without colour–magnitude cut")

fig, ax = plt.subplots()
ax.errorbar(x, contrast_cmd, yerr=contrast_cmd_error, fmt="o-", label="With colour–magnitude cut")
ax.errorbar(x, contrast_no_cmd, yerr=contrast_no_cmd_error, fmt="s--", label="Without colour–magnitude cut")
ax.axhline(0, color="black", linestyle=":")
ax.set_xlabel(r"Along-stream angle $\phi_1$ (degrees)")
ax.set_ylabel(r"Density contrast $\delta$")
ax.legend(loc="upper left")
fig.tight_layout()

spacing = x[1] - x[0]
hannwindow = np.hanning(len(x) + 1)[:-1] 

def stream_spectrum(delta):
    frequency, power = periodogram(delta, fs=1 / spacing, window = hannwindow, detrend = "constant", scaling = "spectrum")
    pos = frequency > 0
    ang_scale = 1/frequency[pos]
    amplitude = np.sqrt(power[pos] * np.ptp(x))
    order = np.argsort(ang_scale)
    return ang_scale[order], amplitude[order]

scale, amplitude_cmd = stream_spectrum(contrast_cmd)
_, amplitude_no_cmd = stream_spectrum(contrast_no_cmd)

fig, ax = plt.subplots()
ax.loglog(scale, amplitude_cmd, "o-", label="With colour–magnitude cut")
ax.loglog(scale, amplitude_no_cmd, "s--", label="Without colour–magnitude cut")
ax.set_xlabel("Angular scale (degrees)")
ax.set_ylabel(r"Spectral amplitude $\sqrt{P}$ (deg$^{1/2}$)")
ax.legend(loc="upper left")
fig.tight_layout()
plt.show()


rng = np.random.default_rng(474)

def sample_spectra(profile, errors, generator, n_trials):
    amplitudes = np.empty((n_trials, len(scale)))
    for i in range(n_trials):
        perturbed_profile = profile + generator.normal(loc=0.0, scale=errors)
        _, amplitudes[i] = stream_spectrum(perturbed_profile)
    return amplitudes

def counting_noise_spectra(errors, n_trials=10000):
    amplitudes = sample_spectra(0.0, errors, rng, n_trials)
    return np.percentile(amplitudes, [16, 50, 84, 95], axis=0)

noise_cmd = counting_noise_spectra(contrast_cmd_error)
noise_no_cmd = counting_noise_spectra(contrast_no_cmd_error)

fig, axes = plt.subplots(2, 1, figsize=(7, 7), sharex=True, sharey=True)
cases = [(amplitude_cmd, noise_cmd, "With colour–magnitude cut", "tab:blue"), (amplitude_no_cmd, noise_no_cmd, "Without colour–magnitude cut", "tab:orange")]

for ax, (observed, noise, label, colour) in zip(axes, cases):
    low, median, high, upper95 = noise
    ax.loglog(scale, observed, "o-", color=colour, label=label)
    ax.loglog(scale, median, "--", color="0.3", label="Median")
    ax.fill_between(scale, low, high, color="0.7", alpha=0.4, label="Middle 68%")
    ax.loglog(scale, upper95, ":", color="black", label="95th percentile")
    ax.set_ylabel(r"Spectral amplitude (sqrt degrees)")
    ax.legend(loc="best")
axes[-1].set_xlabel("Angular scale (degrees)")
fig.tight_layout()
plt.show()

twomasks = pm & cmd
on_counts_cmd = count(on & keep)
control_spectra = {}
control_errors = {}

for label, control_mask in [("Lower off-stream", off_lower),("Upper off-stream", off_upper)]:
    off_counts = count(control_mask & keep)
    net_control = on_counts_cmd - 2 * off_counts
    sigma_control = np.sqrt(on_counts_cmd + 4 * off_counts)
    density_control = net_control[arm] / bin_width
    error_control = sigma_control[arm] / bin_width
    fit_control, reference_control, contrast_control, control_error = fit_density_profile(density_control, error_control, label)
    control_errors[label] = control_error
    _, control_spectra[label] = stream_spectrum(contrast_control)

fig, ax = plt.subplots()
ax.loglog(scale, amplitude_cmd, "o-", color="black",label="on stream")
for label, amplitude in control_spectra.items():
    ax.loglog(scale, amplitude, "s--", label=label)
ax.set_xlabel("Angular scale (degrees)")
ax.set_ylabel(r"Spectral amplitude (sqrt degrees)")
ax.legend(loc="best")
fig.tight_layout()
plt.show()

for label, errors in control_errors.items():
    noise_limits = counting_noise_spectra(errors)
    observed = control_spectra[label]
    print(f"\n{label}")
    print("Scale (deg) | Observed amplitude | Noise 95th percentile")
    for target in [10.0, 15.0, 30.0]:
        j = np.argmin(np.abs(scale - target))
        print(
            f"{scale[j]:11.1f} | "
            f"{observed[j]:18.3f} | "
            f"{noise_limits[3, j]:21.3f}"
        )

measurement_rng = np.random.default_rng(475)

def spectrum_uncertainty(profile, errors, n_trials=10000):
    amplitudes = sample_spectra(profile, errors, measurement_rng, n_trials)
    return np.percentile(amplitudes, [16, 50, 84], axis=0)

measurement_cases = [
    ("With colour–magnitude cut", contrast_cmd, contrast_cmd_error, noise_cmd, "tab:blue"),
    ("Without colour–magnitude cut",contrast_no_cmd, contrast_no_cmd_error,noise_no_cmd, "tab:orange")
]

observed_uncertainties = {}
fig, axes = plt.subplots(2, 1, figsize=(7, 7), sharex=True, sharey=True)

for ax, (label, profile, errors, noise, colour) in zip(axes, measurement_cases):
    low, median, high = spectrum_uncertainty(profile, errors)
    observed_uncertainties[label] = np.array([low, median, high])

    ax.errorbar(scale, median, yerr=np.array([median - low, high - median]), fmt="o-", color=colour, capsize=3, label=label)
    ax.plot(scale, noise[1], "--", color="0.3", label="Median")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylabel(r"Spectral amplitude (sqrt degrees)")
    ax.legend(loc="best")

axes[-1].set_xlabel("Angular scale (degrees)")
fig.tight_layout()
plt.show()