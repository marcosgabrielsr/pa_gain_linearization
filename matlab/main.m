% =====================================================================
%
% Loading Pytorch Models to matlab and running simulations
%
% ====================================================================
%% 1. Setup
clc; clear;

% Data Files Path
root = fileparts(fileparts(mfilename("fullpath")));   % raiz do projeto
path_test_input = fullfile(root, "data", "raw", "APA_200MHz", "test_input.csv");
path_test_output = fullfile(root, "data", "raw", "APA_200MHz", "test_output.csv");

% Exported Models Path
path_pa_lstm = fullfile(root, "results", "models", "pa", "best_model.pt2");
path_pa_lstm_scaler = fullfile(root, "results", "models", "pa", "scalers.json");
path_dpd_lstm = fullfile(root, "results", "models", "dpd", "best_model.pt2");
path_dpd_lstm_scaler = fullfile(root, "results", "models", "dpd", "scalers.json");

% Reading the signal from .csv files
x = readmatrix(path_test_input);
y = readmatrix(path_test_output);
spa = jsondecode(fileread(path_pa_lstm_scaler));
sdpd = jsondecode(fileread(path_dpd_lstm_scaler));

% Converting signal to complex representation
x = x(:,1) + 1j*x(:,2);
y = y(:,1) + 1j*y(:,2);
iq = [real(x) imag(x)];

% Applying normalization
iqn = (iq - sdpd.scaler_x.mean') ./ sdpd.scaler_x.scale';

%% 2. Loading Networks
net_pa = importNetworkFromPyTorch(path_pa_lstm);
net_dpd = importNetworkFromPyTorch(path_dpd_lstm);

%% 3. Cascade DPD -> PA
wd = sdpd.ws;
wp = spa.ws;

% u leaves the DPD normalized with the DPD scaler_x and enters the PA as is
assert(isequal(sdpd.scaler_x, spa.scaler_x), "DPD and PA scaler_x differ");

% DPD: normalized x -> (normalized) u (scaler_x)
Xd = make_windows(iqn, wd);                                      % (2, B, wd)
f = extractdata(predict(net_dpd, dlarray(single(Xd), "CBT")));   % (2, B)
un = double(Xd(:, :, end) + f)';                                 % (B, 2)

% PA: normalized u -> normalized y_hat (scaler_y)
Xp = make_windows(un, wp);
yhn = double(extractdata(predict(net_pa, dlarray(single(Xp), "CBT"))))'; % (B', 2)

% Denormalize and go back to complex
%   u(k)     <-> x(k + wd - 1)
%   y_hat(k) <-> x(k + wd + wp - 2)
u = un .* sdpd.scaler_x.scale' + sdpd.scaler_x.mean';
y_hat = yhn .* spa.scaler_y.scale' + spa.scaler_y.mean';
u = u(:, 1) + 1j*u(:, 2);
y_hat = y_hat(:, 1) + 1j*y_hat(:, 2);

%% 4. Baseline: PA without DPD
%   y_pa(k) <-> x(k + wp - 1)
iqn_pa = (iq - spa.scaler_x.mean') ./ spa.scaler_x.scale';
Xb = make_windows(iqn_pa, wp);
ybn = double(extractdata(predict(net_pa, dlarray(single(Xb), "CBT"))))';
y_pa = ybn .* spa.scaler_y.scale' + spa.scaler_y.mean';
y_pa = y_pa(:, 1) + 1j*y_pa(:, 2);

%% 5. Check against PyTorch
ref = load(fullfile(root, "results", "models", "python_reference.mat"));
fprintf("max |u - u_py|        = %.2e\n", max(abs(u - ref.u)));
fprintf("max |y_hat - y_hat_py| = %.2e\n", max(abs(y_hat - ref.y_hat)));
fprintf("max |y_pa - y_pa_py|   = %.2e\n", max(abs(y_pa - ref.y_pa)));

%% 6. Metrics against the linear target G*x
lg = jsondecode(fileread(fullfile(root, "results", "models", "pa", "linear_gain.json")));
spec = jsondecode(fileread(fullfile(root, "data", "raw", "APA_200MHz", "spec.json")));
G = lg.gi + 1j*lg.gq;
fs = spec.input_signal_fs;
bw = spec.bw_main_ch;

% Everything aligned with x(wd+wp-1:end), as in dpd_lstm.ipynb
x_t = x(wd+wp-1:end);
target = G * x_t;
y_nodpd = y_pa(wd:end);
y_dpd = y_hat;
u_t = u(wp:end);

names = ["nodpd", "dpd"];
outs = {y_nodpd, y_dpd};
fprintf("\n%-12s %10s %10s %10s\n", "", "NMSE (dB)", "EVM (%)", "ACEPR (dB)");
for i = 1:2
    m = [nmse_db(target, outs{i}), evm_pct(target, outs{i}), acepr_db(target, outs{i}, fs, bw)];
    m_py = [ref.("nmse_" + names(i)), ref.("evm_" + names(i)), ref.("acepr_" + names(i))];
    fprintf("%-12s %10.3f %10.3f %10.3f\n", names(i) + " (MATLAB)", m);
    fprintf("%-12s %10.3f %10.3f %10.3f\n", names(i) + " (Python)", m_py);
end
fprintf("max |u| = %.3f  (max |x| = %.3f)\n", max(abs(u_t)), max(abs(x_t)));

%% 7. Figures: AM/AM, AM/PM and PSD, without and with DPD
labels = ["Target G·x", "Without DPD", "With DPD"];
sigs = {target, y_nodpd, y_dpd};

figure("Name", "AM/AM and AM/PM");
tiledlayout(1, 2);
ax_am = nexttile; hold(ax_am, "on");
ax_pm = nexttile; hold(ax_pm, "on");
for i = 1:3
    scatter(ax_am, abs(x_t), abs(sigs{i}), 2, "filled", "DisplayName", labels(i));
    scatter(ax_pm, abs(x_t), rad2deg(angle(sigs{i} .* conj(x_t))), 2, "filled", "DisplayName", labels(i));
end
xlabel(ax_am, "|x|"); ylabel(ax_am, "|y|"); title(ax_am, "AM/AM");
xlabel(ax_pm, "|x|"); ylabel(ax_pm, "\angle y - \angle x (°)"); title(ax_pm, "AM/PM");
for ax = [ax_am ax_pm]
    grid(ax, "on"); legend(ax, "Location", "best");
end

figure("Name", "PSD");
hold on;
for i = 1:3
    [f, p] = psd_db(sigs{i}, fs);
    plot(f / 1e6, p, "LineWidth", 1, "DisplayName", labels(i));
end
xline([-1.5 -0.5 0.5 1.5] * bw / 1e6, "k--", "HandleVisibility", "off");
xlabel("f (MHz)"); ylabel("PSD (dB/Hz)"); title("PSD — test set");
grid on; legend("Location", "best");

%% 8. 256-QAM EVM and constellation, without and with DPD (src/metrics/evm_256qam.py)
% One OFDM symbol (32768 + 2304 samples) is longer than the test set, so the demodulation runs over the
% whole record (train + val + test, in temporal order) and only blocks after the training are kept.
% Zeros before the start keep one output per input sample, aligned with x_all
data_dir = fullfile(root, "data", "raw", "APA_200MHz");
x_parts = arrayfun(@(p) read_complex(fullfile(data_dir, p + "_input.csv")), ["train" "val" "test"], ...
                  "UniformOutput", false);
x_all = vertcat(x_parts{:});
region = [numel(x_parts{1}), numel(x_all)];          % 0-based [start, end), as in Python

y_all_nodpd = run_pa_net(net_pa, [zeros(wp-1, 1); x_all], spa);
y_all_dpd = run_dpd_net(net_dpd, net_pa, [zeros(wd+wp-2, 1); x_all], sdpd, spa);

qam_names = ["nodpd", "dpd"];
qam_titles = ["Without DPD (PA LSTM)", "With DPD (DPD + PA LSTM)"];
qam_outs = {y_all_nodpd, y_all_dpd};
fprintf("\n%-16s %10s %10s %10s %7s\n", "256-QAM EVM", "vs grid", "vs input", "floor", "blocks");
for i = 1:2
    r = evm_256qam(x_all, qam_outs{i}, fs, region, qam_titles(i));
    r_py = [ref.("qam_" + qam_names(i) + "_grid"), ref.("qam_" + qam_names(i) + "_input"), ...
            ref.("qam_" + qam_names(i) + "_floor"), double(ref.("qam_" + qam_names(i) + "_blocks"))];
    fprintf("%-16s %10.3f %10.3f %10.3f %7d\n", qam_names(i) + " (MATLAB)", r.grid, r.input, r.floor, r.blocks);
    fprintf("%-16s %10.3f %10.3f %10.3f %7d\n", qam_names(i) + " (Python)", r_py);
end

%% Useful functions
% Make the sliding windows
function X = make_windows(iq, ws)
    N = size(iq, 1);
    B = N - ws + 1;
    idx = (1:B)' + (0:ws-1);                       % (B, ws): índices de cada janela
    I = iq(:, 1);  Q = iq(:, 2);
    X = permute(cat(3, I(idx), Q(idx)), [3 1 2]);  % (2, B, ws)
end
% Metrics (same formulas as src/metrics/metrics.py)
function v = nmse_db(y_true, y_pred)
    v = 10*log10(sum(abs(y_true - y_pred).^2) / sum(abs(y_true).^2));
end

function v = evm_pct(y_true, y_pred)
    v = 100 * sqrt(mean(abs(y_true - y_pred).^2)) / sqrt(mean(abs(y_true).^2));
end

% Welch PSD like scipy.signal.welch: periodic Hann, 50 % overlap, two-sided, centered at 0 Hz.
% Written by hand so it does not need the Signal Processing Toolbox (hann/pwelch)
function [f, p] = psd_lin(sig, fs, nperseg)
    if nargin < 3, nperseg = 2048; end
    sig = sig(:);
    n = min(nperseg, numel(sig));
    w = 0.5 - 0.5*cos(2*pi*(0:n-1)'/n);            % periodic Hann
    step = n - floor(n/2);
    K = floor((numel(sig) - n) / step) + 1;        % number of segments
    p = zeros(n, 1);
    for k = 0:K-1
        p = p + abs(fft(sig(k*step + (1:n)) .* w)).^2;
    end
    p = fftshift(p / (K * fs * sum(w.^2)));        % density, averaged over the segments
    f = ((0:n-1)' - floor(n/2)) * fs / n;          % -fs/2 .. fs/2 - fs/n
end

function [f, p] = psd_db(sig, fs, nperseg)
    if nargin < 3, nperseg = 2048; end
    [f, p] = psd_lin(sig, fs, nperseg);
    p = 10*log10(p + 1e-30);
end

% ACEPR (worst side): error power in the adjacent channel / signal power in the main channel
function v = acepr_db(y_true, y_pred, fs, bw, nperseg)
    if nargin < 5, nperseg = 2048; end
    assert(1.5*bw <= fs/2, "adjacent channel goes beyond fs/2");
    [f, p_err] = psd_lin(y_true - y_pred, fs, nperseg);
    [~, p_sig] = psd_lin(y_true, fs, nperseg);
    main = abs(f) <= bw/2;
    lower = f >= -1.5*bw & f < -bw/2;
    upper = f > bw/2 & f <= 1.5*bw;
    v = 10*log10(max(sum(p_err(lower)), sum(p_err(upper))) / sum(p_sig(main)));
end

% ---------------- Cascade over a whole complex signal ----------------
function z = read_complex(path)
    iq = readmatrix(path);
    z = iq(:, 1) + 1j*iq(:, 2);
end

function y = run_pa_net(net_pa, x, spa)
    % PA LSTM alone: y(k) <-> x(k + wp - 1)
    iqn = ([real(x) imag(x)] - spa.scaler_x.mean') ./ spa.scaler_x.scale';
    yn = double(extractdata(predict(net_pa, dlarray(single(make_windows(iqn, spa.ws)), "CBT"))))';
    y = yn .* spa.scaler_y.scale' + spa.scaler_y.mean';
    y = y(:, 1) + 1j*y(:, 2);
end

function y = run_dpd_net(net_dpd, net_pa, x, sdpd, spa)
    % DPD + PA LSTM: y(k) <-> x(k + wd + wp - 2)
    iqn = ([real(x) imag(x)] - sdpd.scaler_x.mean') ./ sdpd.scaler_x.scale';
    Xd = make_windows(iqn, sdpd.ws);
    un = double(Xd(:, :, end) + extractdata(predict(net_dpd, dlarray(single(Xd), "CBT"))))';
    yn = double(extractdata(predict(net_pa, dlarray(single(make_windows(un, spa.ws)), "CBT"))))';
    y = yn .* spa.scaler_y.scale' + spa.scaler_y.mean';
    y = y(:, 1) + 1j*y(:, 2);
end

% ---------------- 256-QAM EVM (port of src/metrics/evm_256qam.py) ----------------
% Sample positions (ini, p, region) are 0-based, as in Python; they are converted only when indexing
function r = evm_256qam(x, y, fs, region, plot_title)
    carriers = [-80e6 -40e6 0 40e6 80e6];
    nfft = 32768; cp = 2304; n_sc = 1200; width = 40e6;
    levels = -15:2:15;
    esc = sqrt(2*mean(levels.^2));                   % rms of the grid, sqrt(170)
    [I, Q] = meshgrid(levels);
    grid_pts = (I(:) + 1j*Q(:)) / esc;               % normalized grid, for the plot

    [Xb, Yb] = qam_demodulate(x, y, fs, carriers, nfft, cp, n_sc, width, region);
    e_in = 0; r_in = 0; e_gr = 0; r_gr = 0; e_x = 0; r_x = 0;
    pts_x = []; pts_y = []; used = 0;
    for b = 1:numel(Xb)
        X = Xb{b}; Y = Yb{b};
        m = abs(X).^2 > 0.01*median(abs(X).^2);      % drops empty subcarriers
        X = X(m); Y = Y(m);
        h = qam_grid_correction(X, esc);
        v = X*h;
        if mean(abs(v - qam_decide(v)) < 0.5) < 0.8  % not a 256-QAM block
            continue
        end
        used = used + 1;
        g = sum(conj(X).*Y) / sum(conj(X).*X);      % complex gain of the output relative to the input
        e_in = e_in + sum(abs(Y - g*X).^2);  r_in = r_in + sum(abs(g*X).^2);
        vy = Y/g*h;  dy = qam_decide(vy);
        e_gr = e_gr + sum(abs(vy - dy).^2);  r_gr = r_gr + sum(abs(dy).^2);
        vx = X*h;  dx = qam_decide(vx);
        e_x = e_x + sum(abs(vx - dx).^2);  r_x = r_x + sum(abs(dx).^2);
        pts_x = [pts_x; vx/esc]; pts_y = [pts_y; vy/esc]; %#ok<AGROW>
    end
    assert(used > 0, "no 256-QAM block found");
    r = struct("grid", 100*sqrt(e_gr/r_gr), "input", 100*sqrt(e_in/r_in), ...
               "floor", 100*sqrt(e_x/r_x), "blocks", used);

    figure("Name", "256-QAM — " + plot_title);
    tiledlayout(1, 2);
    titles = [sprintf("Input\nEVM RMS vs grid: %.2f %%", r.floor), ...
              sprintf("%s\nEVM RMS: %.2f %% vs input, %.2f %% vs grid", plot_title, r.input, r.grid)];
    pts = {pts_x, pts_y};
    colors = {[0.5 0.5 0.5], [0.12 0.37 0.72]};
    for k = 1:2
        ax = nexttile; hold(ax, "on");
        scatter(ax, real(pts{k}), imag(pts{k}), 2, colors{k}, "filled", "MarkerFaceAlpha", 0.7);
        plot(ax, real(grid_pts), imag(grid_pts), "+", "Color", [0.84 0.15 0.16], "MarkerSize", 4);
        axis(ax, "equal"); xlim(ax, [-1.3 1.3]); ylim(ax, [-1.3 1.3]);
        xlabel(ax, "I"); ylabel(ax, "Q"); title(ax, titles(k), "FontSize", 10);
    end
end

function d = qam_decide(v)
    % Nearest 256-QAM point: nearest odd integer, limited to +-15
    q = @(u) min(max(2*round((u - 1)/2) + 1, -15), 15);
    d = q(real(v)) + 1j*q(imag(v));
end

function h = qam_grid_correction(X, esc)
    % Complex factor h such that X*h lies on the grid: scale, 4th-power rotation, decision refinement
    h = esc / sqrt(mean(abs(X).^2));
    h = h * exp(-1j*angle(-mean((X*h).^4))/4);
    for it = 1:15
        v = X*h;
        h = h * sum(conj(v).*qam_decide(v)) / sum(conj(v).*v);
    end
end

function [Xb, Yb] = qam_demodulate(x, y, fs, carriers, nfft, cp, n_sc, width, region)
    % Input and output subcarriers, block by block. The timing comes only from the input x
    Xb = {}; Yb = {};
    L = numel(x);
    for fc = carriers
        sx = qam_isolate(x, fc, fs, width);
        sy = qam_isolate(y, fc, fs, width);
        for p = qam_symbol_starts(sx, nfft, cp)
            cand = p + cp + (-40:40);
            cand = cand(cand + nfft <= L);           % fine adjustment of +-40 samples
            k = zeros(size(cand));
            for c = 1:numel(cand)
                k(c) = qam_kurtosis(qam_subcarriers(sx, cand(c), nfft, n_sc));
            end
            [~, c] = min(k);
            ini = cand(c);
            inside = max(0, min(region(2), ini + nfft) - max(region(1), ini)) / nfft;
            if inside <= 0.5
                continue
            end
            Xb{end+1} = qam_subcarriers(sx, ini, nfft, n_sc); %#ok<AGROW>
            Yb{end+1} = qam_subcarriers(sy, ini, nfft, n_sc); %#ok<AGROW>
        end
    end
end

function s = qam_isolate(s, fc, fs, width)
    % Carrier fc moved to baseband, rectangular band-pass of +-width/2
    N = numel(s);
    F = fftshift(fft(s .* exp(-2j*pi*fc*(0:N-1)'/fs)));
    c = floor(N/2) + 1;                              % 1-based center bin
    half = round(width/2 * N / fs);
    Ff = zeros(size(F));
    Ff(c-half:c+half) = F(c-half:c+half);
    s = ifft(ifftshift(Ff));
end

function v = qam_subcarriers(sb, ini, nfft, n_sc)
    % FFT of one symbol (starting at 0-based ini) -> n_sc data subcarriers, without DC
    F = fftshift(fft(sb(ini+1:ini+nfft)));
    dc = nfft/2 + 1;                                 % 1-based DC bin
    v = [F(dc-n_sc/2:dc-1); F(dc+1:dc+n_sc/2)];
end

function starts = qam_symbol_starts(sb, nfft, cp)
    % 0-based starts of the cyclic prefixes, from the correlation s[n] s*[n+nfft]
    L = numel(sb);
    M = L - nfft;
    cs = [0; cumsum(sb(1:M) .* conj(sb(nfft+1:end)))];
    corr = abs(cs(cp+1:end) - cs(1:end-cp));
    e = [0; cumsum(abs(sb).^2)];
    e1 = e(cp+1:M+1) - e(1:M-cp+1);
    e2 = e(nfft+cp+1:end) - e(nfft+1:L-cp+1);
    n = numel(e1);
    r = corr(1:n) ./ sqrt(e1 .* e2(1:n) + 1e-30);
    p = find_peaks(r, 0.5, floor(nfft/2)) - 1;       % 0-based
    starts = p(p + floor(cp/2) + nfft <= L)';
end

function idx = find_peaks(r, height, distance)
    % Like scipy.signal.find_peaks(r, height=height, distance=distance), without plateaus.
    % Returns 1-based indices in increasing order
    r = r(:);
    idx = find(r(2:end-1) > r(1:end-2) & r(2:end-1) > r(3:end)) + 1;
    idx = idx(r(idx) >= height);
    keep = true(size(idx));
    [~, order] = sort(r(idx), "descend");
    for j = order'
        if keep(j)
            near = abs(idx - idx(j)) < distance;
            near(j) = false;
            keep(near) = false;
        end
    end
    idx = idx(keep);
end

function k = qam_kurtosis(v)
    % Minimal when the FFT window is aligned with the symbol
    k = mean(real(v).^4) / mean(real(v).^2)^2 + mean(imag(v).^4) / mean(imag(v).^2)^2;
end
