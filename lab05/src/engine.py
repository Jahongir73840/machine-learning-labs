"""A scalar automatic-differentiation engine (reverse mode).

Every arithmetic operation on Value objects creates a new Value that remembers
  - data       : the forward result (a Python float)
  - grad       : d(output)/d(this node), filled in by backward()
  - _parents   : the Values it was computed from (edges of the graph)
  - _op        : a label for printing the graph
  - _backward  : the local derivative rule - a closure that takes this node's
                 grad and ADDS (chain rule) the contribution to every parent's grad.
So the forward pass builds the computation graph as a side effect, exactly like
PyTorch's define-by-run (eager) autograd.

backward():
  1. topologically sort the graph reachable from the output (parents before children),
  2. set output.grad = 1 (d out / d out),
  3. visit the nodes in reverse topological order and call each _backward,
  4. gradients are ACCUMULATED (+=), never overwritten, so a Value used in
     several places receives the sum of all paths (multivariate chain rule).
"""
import math


class Value:
    __slots__ = ("data", "grad", "_parents", "_op", "_backward")

    def __init__(self, data, parents=(), op=""):
        self.data = float(data)
        self.grad = 0.0
        self._parents = tuple(parents)
        self._op = op
        self._backward = lambda: None  # leaves have no local rule

    def __repr__(self):
        return f"Value(data={self.data:.6g}, grad={self.grad:.6g}, op='{self._op}')"

    # ---------------------------------------------------------------- primitives
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():  # d(a+b)/da = 1, d(a+b)/db = 1
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():  # d(ab)/da = b, d(ab)/db = a
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __pow__(self, k):
        assert isinstance(k, (int, float)), "only constant exponents are supported"
        out = Value(self.data ** k, (self,), f"**{k}")

        def _backward():  # d(a^k)/da = k a^(k-1)
            self.grad += k * self.data ** (k - 1) * out.grad

        out._backward = _backward
        return out

    def relu(self):
        out = Value(self.data if self.data > 0 else 0.0, (self,), "relu")

        def _backward():  # derivative 1 for a > 0, 0 otherwise (0 at a == 0, as in PyTorch)
            self.grad += (1.0 if self.data > 0 else 0.0) * out.grad

        out._backward = _backward
        return out

    # Extra unary ops needed for the make_moons model (sigmoid output + BCE loss).
    def exp(self):
        out = Value(math.exp(self.data), (self,), "exp")

        def _backward():
            self.grad += out.data * out.grad

        out._backward = _backward
        return out

    def log(self):
        out = Value(math.log(self.data), (self,), "log")

        def _backward():
            self.grad += (1.0 / self.data) * out.grad

        out._backward = _backward
        return out

    def sigmoid(self):
        s = 1.0 / (1.0 + math.exp(-self.data))
        out = Value(s, (self,), "sigmoid")

        def _backward():  # s (1 - s)
            self.grad += s * (1.0 - s) * out.grad

        out._backward = _backward
        return out

    # -------------------------------------------- derived ops (built from primitives)
    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-other if isinstance(other, Value) else Value(-other))

    def __truediv__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return self * other ** -1

    __radd__ = __add__
    __rmul__ = __mul__

    def __rsub__(self, other):
        return Value(other) - self

    def __rtruediv__(self, other):
        return Value(other) / self

    # ------------------------------------------------------------------- backward
    def topological_order(self):
        """Iterative DFS post-order: every node appears after all of its parents."""
        order, visited = [], set()
        stack = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
                continue
            if id(node) in visited:
                continue
            visited.add(id(node))
            stack.append((node, True))
            for p in node._parents:
                if id(p) not in visited:
                    stack.append((p, False))
        return order

    def backward(self):
        order = self.topological_order()
        self.grad = 1.0
        for node in reversed(order):
            node._backward()
        return order


def vsum(values):
    """Sum of a list of Values as one chain of '+' nodes (the .sum() of a vector)."""
    total = Value(0.0)
    for v in values:
        total = total + v
    return total


def zero_grad(values):
    for v in values:
        v.grad = 0.0
