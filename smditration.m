% A Comprehensive Guide to Single Diode Model Parameter Extraction from Datasheet
% This script uses the Harris Hawks Optimization (HHO) metaheuristic algorithm
% to find the five key parameters (IL, I0, n, Rs, Rsh) that match the
% manufacturer's datasheet values (Voc, Isc, Vmp, Imp).

clear; clc; close all;

%% 1. Setup: Constants and Datasheet Values
% =========================================================================
% Physical Constants
q = 1.60217662e-19; % Elementary charge [C]
k = 1.38064852e-23; % Boltzmann constant [J/K]
T_ref = 273.15 + 25; % Reference temperature at STC [K]

% --- Datasheet Parameters for the 245W CIGS Module ---
Voc_data = 74.77;    % Open circuit voltage [V]
Isc_data = 4.42;     % Short circuit current [A]
Vmp_data = 61.60;    % Maximum power voltage [V]
Imp_data = 3.85;     % Maximum power current [A]
Ns = 112;            % Number of cells in series

% Thermal voltage at reference temperature
Vt = (Ns * k * T_ref) / q;

%% 2. Harris Hawks Optimization (HHO) Setup
% =========================================================================
% HHO Algorithm Parameters
populationSize = 50;    % Number of search agents (hawks)
maxIterations = 500;    % Maximum number of iterations

% Define the search space for the 5 parameters: p = [IL, I0, n, Rs, Rsh]
% These bounds are chosen based on typical values for PV modules.
param_min = [Isc_data*0.8, 1e-12, 1.0, 0.01, 10];    % Lower bounds
param_max = [Isc_data*1.2, 1e-6,  2.0, 2.0,  5000];  % Upper bounds
numParams = 5; % Number of parameters to optimize

%% 3. HHO Algorithm Implementation
% =========================================================================
fprintf('Starting Harris Hawks Optimization...\n');

% Initialize the positions of hawks
hawk_positions = zeros(populationSize, numParams);
for i = 1:numParams
    hawk_positions(:, i) = unifrnd(param_min(i), param_max(i), populationSize, 1);
end

% Initialize rabbit (best solution)
rabbit_position = zeros(1, numParams);
rabbit_fitness = inf;

% Main HHO Loop
convergence_curve = zeros(1, maxIterations);

for t = 1:maxIterations
    
    % --- Fitness Evaluation ---
    for i = 1:populationSize
        % Ensure hawks are within bounds
        hawk_positions(i, :) = max(hawk_positions(i, :), param_min);
        hawk_positions(i, :) = min(hawk_positions(i, :), param_max);
        
        % Calculate fitness (error) using the objective function
        fitness = objective_function(hawk_positions(i, :), Voc_data, Isc_data, Vmp_data, Imp_data, Vt);
        
        % Update the rabbit if a better solution is found
        if fitness < rabbit_fitness
            rabbit_fitness = fitness;
            rabbit_position = hawk_positions(i, :);
        end
    end
    
    % --- Update Hawk Positions ---
    E0 = 2 * rand() - 1; % Initial escaping energy
    E = 2 * E0 * (1 - (t / maxIterations)); % Escaping energy decreases over iterations
    
    for i = 1:populationSize
        
        r = rand(); % Random number 
        
        % --- Exploration Phase ---
        if abs(E) >= 1
            q_rand = randi(populationSize);
            X_rand = hawk_positions(q_rand, :);
            X_m = mean(hawk_positions);
            
            hawk_positions(i, :) = X_rand - rand() * abs(X_rand - 2 * rand() * hawk_positions(i, :));
        
        % --- Exploitation Phase ---
        elseif abs(E) < 1
            J = 2 * (1 - rand()); % Jump strength
            
            % Soft besiege
            if r >= 0.5 && abs(E) >= 0.5
                hawk_positions(i, :) = (rabbit_position - hawk_positions(i, :)) - E * abs(J * rabbit_position - hawk_positions(i, :));
            
            % Hard besiege
            elseif r >= 0.5 && abs(E) < 0.5
                hawk_positions(i, :) = rabbit_position - E * abs(rabbit_position - hawk_positions(i, :));
            
            % Soft besiege with rapid dives
            elseif r < 0.5 && abs(E) >= 0.5
                Y = rabbit_position - E * abs(J * rabbit_position - hawk_positions(i, :));
                Z = Y + rand(1, numParams).* levy_flight(numParams);
                if objective_function(Y, Voc_data, Isc_data, Vmp_data, Imp_data, Vt) < objective_function(hawk_positions(i,:), Voc_data, Isc_data, Vmp_data, Imp_data, Vt)
                    hawk_positions(i, :) = Y;
                elseif objective_function(Z, Voc_data, Isc_data, Vmp_data, Imp_data, Vt) < objective_function(hawk_positions(i,:), Voc_data, Isc_data, Vmp_data, Imp_data, Vt)
                    hawk_positions(i, :) = Z;
                end
            
            % Hard besiege with rapid dives
            elseif r < 0.5 && abs(E) < 0.5
                Y = rabbit_position - E * abs(J * rabbit_position - mean(hawk_positions));
                Z = Y + rand(1, numParams).* levy_flight(numParams);
                if objective_function(Y, Voc_data, Isc_data, Vmp_data, Imp_data, Vt) < objective_function(hawk_positions(i,:), Voc_data, Isc_data, Vmp_data, Imp_data, Vt)
                    hawk_positions(i, :) = Y;
                elseif objective_function(Z, Voc_data, Isc_data, Vmp_data, Imp_data, Vt) < objective_function(hawk_positions(i,:), Voc_data, Isc_data, Vmp_data, Imp_data, Vt)
                    hawk_positions(i, :) = Z;
                end
            end
        end
    end
    
    convergence_curve(t) = rabbit_fitness;
    if mod(t, 50) == 0
        fprintf('Iteration %d, Best Fitness (RMSE) = %.4e\n', t, rabbit_fitness);
    end
end

fprintf('\nOptimization Complete.\n\n');
fprintf('Fitted Parameters:\n');
fprintf('  IL  = %.4f A\n', rabbit_position(1));
fprintf('  I0  = %.2e A\n', rabbit_position(2));
fprintf('  n   = %.4f\n', rabbit_position(3));
fprintf('  Rs  = %.4f Ohms\n', rabbit_position(4));
fprintf('  Rsh = %.2f Ohms\n\n', rabbit_position(5));

%% 4. Visualize and Validate the Results
% =========================================================================
% Unpack the final fitted parameters
IL_fit = rabbit_position(1);
I0_fit = rabbit_position(2);
n_fit  = rabbit_position(3);
Rs_fit = rabbit_position(4);
Rsh_fit= rabbit_position(5);

% Generate smooth I-V and P-V curves using the fitted parameters
V_plot = linspace(0, Voc_data, 200);
I_plot = zeros(size(V_plot));

for i = 1:length(V_plot)
    V = V_plot(i);
    % Define the implicit equation to solve for I. We want f(I) = 0.
    implicit_eq = @(I) IL_fit - I0_fit*(exp((V + I*Rs_fit)/(n_fit*Vt)) - 1) - (V + I*Rs_fit)/Rsh_fit - I;
    % Use fzero to find the root (the current I)
    I_plot(i) = fzero(implicit_eq, Isc_data);
end
P_plot = V_plot.* I_plot;

% --- Plotting ---
figure('Position', [100, 100, 1000, 400]);

% I-V Curve Plot
subplot(1, 2, 1);
plot(V_plot, I_plot, 'b-', 'LineWidth', 2, 'DisplayName', 'Fitted Model');
hold on;
plot([0, Vmp_data, Voc_data], [Isc_data, Imp_data, 0], 'ro', 'MarkerFaceColor', 'r', 'MarkerSize', 8, 'DisplayName', 'Datasheet Points');
grid on;
xlabel('Voltage (V)');
ylabel('Current (A)');
title('I-V Curve Validation');
legend('Location', 'southwest');
ylim([0, Isc_data*1.1]);
xlim([0, Voc_data*1.1]);

% P-V Curve Plot
subplot(1, 2, 2);
plot(V_plot, P_plot, 'b-', 'LineWidth', 2, 'DisplayName', 'Fitted Model');
hold on;
plot(Vmp_data, Vmp_data*Imp_data, 'ro', 'MarkerFaceColor', 'r', 'MarkerSize', 8, 'DisplayName', 'Datasheet MPP');
grid on;
xlabel('Voltage (V)');
ylabel('Power (W)');
title('P-V Curve Validation');
legend('Location', 'southeast');
xlim([0, Voc_data*1.1]);

%% 5. Helper Functions
% =========================================================================

% --- Objective Function ---
% Calculates the error between model predictions and datasheet values
function error = objective_function(p, Voc, Isc, Vmp, Imp, Vt)
    IL = p(1); I0 = p(2); n = p(3); Rs = p(4); Rsh = p(5);
    
    % Error at Short Circuit Point (V=0, I=Isc)
    err1 = IL - I0*(exp((Isc*Rs)/(n*Vt)) - 1) - (Isc*Rs)/Rsh - Isc;
    
    % Error at Open Circuit Point (V=Voc, I=0)
    err2 = IL - I0*(exp(Voc/(n*Vt)) - 1) - Voc/Rsh;
    
    % Error at Maximum Power Point (V=Vmp, I=Imp)
    err3 = IL - I0*(exp((Vmp + Imp*Rs)/(n*Vt)) - 1) - (Vmp + Imp*Rs)/Rsh - Imp;
    
    % Total error (Root Mean Square Error)
    error = sqrt(mean(err1.^2 + err2.^2 + err3.^2));
end

% --- Levy Flight Function for HHO ---
function L = levy_flight(d)
    beta = 1.5;
    sigma = (gamma(1 + beta) * sin(pi * beta / 2) / (gamma((1 + beta) / 2) * beta * 2^((beta - 1) / 2)))^(1 / beta);
    u = randn(1, d) * sigma;
    v = randn(1, d);
    step = u./ (abs(v).^(1 / beta));
    L = 0.01 * step;
end