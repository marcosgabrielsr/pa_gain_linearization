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

%% Useful functions
% Make the sliding windows
function X = make_windows(iq, ws)
    N = size(iq, 1);
    B = N - ws + 1;
    idx = (1:B)' + (0:ws-1);                       % (B, ws): índices de cada janela
    I = iq(:, 1);  Q = iq(:, 2);
    X = permute(cat(3, I(idx), Q(idx)), [3 1 2]);  % (2, B, ws)
end