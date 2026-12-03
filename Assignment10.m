clc; clear;

%XOR input and target
X = [0 0; 0 1; 1 0; 1 1];
T = [0; 1; 1; 0];

%Initialize weights and bias
W1 = rand(2,2);
B1 = rand(1,2);

W2 = rand(2,1);
B2 = rand(1,1);

lr = 0.5;
epochs = 5000;

sigmoid = @(x) 1./(1+exp(-x));

for e = 1:epochs
    % forward propagation
    hidden_in = X*W1 + B1;
    hidden_out = sigmoid(hidden_in);
    output_in = hidden_out * W2 + B2;
    output = sigmoid(output_in);

    %Back propagation
    error = T - output;
    d_output = error .* output.*(1- output);
    d_hidden = (d_output * W2').*hidden_out.*(1-hidden_out);

    % update weights
    W2 = W2 + lr * hidden_out' * d_output;
    B2 = B2 + lr * sum(d_output);
    W1 = W1 + lr * X' * d_hidden;
    B1 = B1 + lr * sum(d_hidden);
end
%Display Results
disp("XOR Neural Network Output")
disp("Input1  Input2  Output")

for i = 1:4
    fprintf("%d       %d      %.3f\n", X(i,1), X(i,2), output(i));
end