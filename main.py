from engine import Value

w=Value(3.0)
x=Value(2.0)
b=Value(1.0)
y=Value(10.0)

# Forward propagation
prediction=w*x+b

loss=(prediction-y)**2

# Backpropagation
loss.backward()

print("Prediction:",prediction)
print("Loss:",loss)

print("Weight gradient:",w.grad)
print("Bias gradient:",b.grad)
print("Input gradient:",x.grad)