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

%% Useful functions
% Make the sliding windows
function X = make_windows(iq, ws)
    N = size(iq, 1);
    B = N - ws + 1;
    idx = (1:B)' + (0:ws-1);                       % (B, ws): índices de cada janela
    I = iq(:, 1);  Q = iq(:, 2);
    X = permute(cat(3, I(idx), Q(idx)), [3 1 2]);  % (2, B, ws)
end