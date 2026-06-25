// Building Micrograd https://www.youtube.com/watch?v=VMj-3S1tku0
// https://github.com/karpathy/micrograd

// w0*i0 + b
import Foundation

class Value {
    var value: Double
    var children: [Value] = []
    var gradient: Double = 0
    init(_ value: Double) {
        self.value = value
    }

    func propagate() { }
    func resetGradient() {
        gradient = 0
    }
}

extension Value {
    var id: ObjectIdentifier { ObjectIdentifier(self) }

    func topological() -> [Value] {
        var out: [Value] = []
        var seen: Set<ObjectIdentifier> = []
        var queue: [(Value, shouldAppend: Bool)] = []
        queue.append((self, false))
        while let (node, shouldAppend) = queue.popLast() {
            if shouldAppend {
                out.append(node)
                continue
            }

            guard !seen.contains(node.id) else { continue }
            seen.insert(node.id)
            queue.append((node, true))
            for c in node.children.reversed() { // reversed is unnecessary
                queue.append((c, false))
            }

        }
        return out.reversed()
    }

    func backprop() {
        for node in topological() {
            node.propagate()
        }
    }
}

class Constant: Value, ExpressibleByIntegerLiteral, ExpressibleByFloatLiteral {

    required init(floatLiteral value: Double) {
        super.init(value)
    }

    required init(integerLiteral value: Double) {
        super.init(value)
    }

    override init(_ value: Double) {
        super.init(value)
    }
}

func +(lhs: Value, rhs: Value) -> Value {
    Add(left: lhs, right: rhs)
}

prefix func -(lhs: Value) -> Value {
    lhs * Constant(-1)
}

func *(lhs: Value, rhs: Value) -> Value {
    Mul(left: lhs, right: rhs)
}

func /(lhs: Value, rhs: Value) -> Value {
    Div(left: lhs, right: rhs)
}

func exp(_ input: Value) -> Value {
    Exp(input: input)
}

func log(_ input: Value) -> Value {
    Log(input: input)
}


class Mul: Value {
    let left: Value
    let right: Value
    init(left: Value, right: Value) {
        self.left = left
        self.right = right
        super.init(left.value * right.value)
        self.children = [left, right]
    }
    
    override func propagate() {
        left.gradient += gradient * right.value
        right.gradient += gradient * left.value
    }

    override func resetGradient() {
        gradient = 0
        left.resetGradient()
        right.resetGradient()
    }
}

class Div: Value {
    let left: Value
    let right: Value
    init(left: Value, right: Value) {
        self.left = left
        self.right = right
        super.init(left.value / right.value)
        self.children = [left, right]
    }

    override func propagate() {
        left.gradient += gradient * 1/right.value
        right.gradient += gradient * (-left.value) / (right.value*right.value)
    }

    override func resetGradient() {
        gradient = 0
        left.resetGradient()
        right.resetGradient()
    }
}

class Log: Value {
    let input: Value
    init(input: Value) {
        self.input = input
        super.init(Foundation.log(input.value))
        self.children = [input]
    }

    override func propagate() {
        input.gradient += gradient * 1/input.value
    }

    override func resetGradient() {
        gradient = 0
        input.resetGradient()
    }
}

class Exp: Value {
    let input: Value
    init(input: Value) {
        self.input = input
        super.init(exp(input.value))
        self.children = [input]
    }

    override func propagate() {
        input.gradient += gradient * value
    }

    override func resetGradient() {
        gradient = 0
        input.resetGradient()
    }
}


class Add: Value {
    let left: Value
    let right: Value
    init(left: Value, right: Value) {
        self.left = left
        self.right = right
        super.init(left.value + right.value)
        self.children = [left, right]
    }

    override func propagate() {
        left.gradient += gradient
        right.gradient += gradient
    }

    override func resetGradient() {
        gradient = 0
        left.resetGradient()
        right.resetGradient()
    }
}
