# SpiRob efference copy • recorded-input evaluation

The host directory is ~/github/kapohobay/researcy/explore-architecture. Use the loihi conda environment. adapter.connect() opens the existing loopback service with LOIHI_TOKEN from the environment, checks idle Loihi 1 and uses spirob_dual_add_v1. Within its context, tick(t, phase, load_N, command_kgf) returns the six chip spikes and the candidate reflex event. Use monotonic seconds, unwrapped radians, six current gauge readings in N and the most recent applied command in kgf. Send ordered frames at the original rate. Exit the context on any error. No motor output. Do not run concurrently with another board client.

The CPU computes the one-step residual against a command follower (50 ms nominal update, 0.3 s time constant), then predicts its signed systematic component. Ridge regression uses 49 features with unit penalty, a constant, command in N, changes relative to lags 1/4/10, residuals at those lags, and three sine/cosine harmonics. Predictions are bounded at ±1 N. The predictor is frozen during replay. Quantization, channel blanking, dual-compartment LIF and the coincidence/rise rule retain their previous settings. The six LIF pairs run on chip. The predictor and coincidence gate run in Python. The deployment does not change the server registry or Pi control code.

Run efference.py PATH_TO_physical20 beside circuit.py to fit and score the recordings. ablate.py uses the same residuals but zeros explicit command features. chip.py uses the laptop lap_bridge helper, the project trial layout and a local SSH tunnel to the service. Its 36 quiet ticks between blocks clear the integer state. No hardware fallback is allowed.

| Software replay | Clear events | Clear spikes | Later events | Later spikes | Injected hits |
|---|---:|---:|---:|---:|---:|
| Original LIF | 3 | 79 | 9 | 252 | 18/21 |
| No explicit motor features | 2 | 21 | 8 | 48 | 16/21 |
| Efference copy | 1 | 21 | 8 | 46 | 17/21 |

Each held-out clear lap uses the other two for calibration and starts with fresh sensory state. Later records use all three for calibration, including the saved copy.npy. The later ten laps include their short timing tails. The original reference matches logged spikes and events over all original records. comparison.json gives per-record counts and unwrapped trigger phases in degrees. The 21 separate synthetic tests add 0.65 N on the first two gauges for six frames at seven offsets per clear lap. A hit requires an event during those frames. No independent physical contact labels were recorded. A reduction in later triggers may include missed contacts. No closed-loop improvement can be inferred.

Hardware verification: 9,324 six-channel frames matched across the three scored clear cycles (excluding their timing tail) and four later recordings. The laptop replay verified the first five segments before a service fault interrupted segment six. The host adapter verified both remaining recordings from reset, with 1,458 and 1,460 ticks, 8 and 11 spikes, and events at offsets [935] and [244,939]. Only recorded inputs were used. The board was released.
