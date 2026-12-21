import math


class Value:
  def __init__(self,data,_children=(),_op=""):
    self.data=data
    self.grad=0.0
    self._prev=set(_children)
    self._op=_op
    self._backward=lambda:None

  def __repr__(self):
    return f"Value(data={self.data},grad={self.grad})"

  def __add__(self,other):
    other=other if isinstance(other,Value) else Value(other)

    out=Value(
      self.data+other.data,
      (self,other),
      "+"
    )

    def _backward():
      self.grad+=out.grad
      other.grad+=out.grad

    out._backward=_backward

    return out

  def __mul__(self,other):
    other=other if isinstance(other,Value) else Value(other)

    out=Value(
      self.data*other.data,
      (self,other),
      "*"
    )

    def _backward():
      self.grad+=other.data*out.grad
      other.grad+=self.data*out.grad

    out._backward=_backward

    return out


  def __pow__(self,other):
    if not isinstance(other,(int,float)):
      raise TypeError("Exponent must be a number")

    out=Value(
      self.data**other,
      (self,),
      f"**{other}"
    )

    def _backward():
      if other!=0:
        self.grad+=(
          other*self.data**(other-1)
        )*out.grad

    out._backward=_backward

    return out


  def __neg__(self):
    return self*-1


  def __sub__(self,other):
    return self+(-other)


  def __truediv__(self,other):
    return self*other**-1


  def __radd__(self,other):
    return self+other

  def __rmul__(self,other):
    return self*other

  def __rsub__(self,other):
    return other+(-self)

  def __rtruediv__(self,other):
    return other*self**-1


  def relu(self):
    out=Value(
      max(0,self.data),
      (self,),
      "ReLU"
    )

    def _backward():
      self.grad+=(self.data>0)*out.grad

    out._backward=_backward

    return out

  def tanh(self):
    t=math.tanh(self.data)

    out=Value(
      t,
      (self,),
      "tanh"
    )

    def _backward():
      self.grad+=(1-t**2)*out.grad

    out._backward=_backward

    return out


  def exp(self):
    x=math.exp(self.data)

    out=Value(
      x,
      (self,),
      "exp"
    )

    def _backward():
      self.grad+=x*out.grad

    out._backward=_backward

    return out

  def log(self):
    out=Value(
      math.log(self.data),
      (self,),
      "log"
    )
    def _backward():
      self.grad+=(1/self.data)*out.grad

    out._backward=_backward

    return out

  def sigmoid(self):
    if self.data>=0:
      s=1/(1+math.exp(-self.data))
    else:
      x=math.exp(self.data)
      s=x/(1+x)

    out=Value(
      s,
      (self,),
      "sigmoid"
    )
    def _backward():
      self.grad+=s*(1-s)*out.grad
    out._backward=_backward
    return out

  def backward(self):
    topo=[]
    visited=set()
    def build_topo(v):
      if v not in visited:
        visited.add(v)
        for child in v._prev:
          build_topo(child)
        topo.append(v)
    build_topo(self)
    for node in topo:
      node.grad=0.0

    self.grad=1.0
    for node in reversed(topo):
      node._backward()