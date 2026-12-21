from engine import Value

a=Value(2.0)
b=Value(3.0)
c=Value(4.0)

d=a*b
e=d+c

e.grad=1.0

e._backward()
d._backward()

print("a:",a)
print("b:",b)
print("c:",c)
print("d:",d)
print("e:",e)