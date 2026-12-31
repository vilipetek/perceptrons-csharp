namespace Perceptrons;

/// <summary>
/// Sorts inputs into any number of classes. Every class has its own weights,
/// and the class with the highest score wins.
/// </summary>
/// <typeparam name="TClass">Names the classes, for example string or an enum.</typeparam>
public sealed class MulticlassPerceptron<TClass> where TClass : notnull
{
    private sealed class Scorer(int inputCount)
    {
        public readonly double[] Weights = new double[inputCount];
        public double Bias;

        public double Score(double[] inputs) => Vector.Dot(Weights, inputs) + Bias;

        public void Adjust(double[] inputs, double step)
        {
            Vector.AddScaled(Weights, inputs, step);
            Bias += step;
        }
    }

    private readonly int _inputCount;
    private readonly double _learningRate;
    private readonly Dictionary<TClass, Scorer> _scorers = [];

    public MulticlassPerceptron(int inputCount, double learningRate = 1)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(inputCount);
        _inputCount = inputCount;
        _learningRate = learningRate;
    }

    /// <exception cref="InvalidOperationException">Nothing was learned yet.</exception>
    public TClass Predict(params double[] inputs)
    {
        if (_scorers.Count == 0)
        {
            throw new InvalidOperationException("The perceptron has not learned any classes");
        }
        return _scorers.MaxBy(s => s.Value.Score(inputs)).Key;
    }

    /// <summary>
    /// Shows the perceptron one example. After a wrong answer, the right class
    /// moves towards the inputs and the wrongly chosen class away from them.
    /// </summary>
    /// <returns>True if the answer was already right.</returns>
    public bool Learn(double[] inputs, TClass expected)
    {
        // Check first, so that a rejected example does not add a class.
        if (inputs.Length != _inputCount)
        {
            throw new ArgumentException($"Expected {_inputCount} inputs but got {inputs.Length}");
        }
        if (!_scorers.TryGetValue(expected, out Scorer? right))
        {
            right = new Scorer(_inputCount);
            _scorers.Add(expected, right);
        }

        TClass answer = Predict(inputs);
        if (answer.Equals(expected))
        {
            return true;
        }

        right.Adjust(inputs, _learningRate);
        _scorers[answer].Adjust(inputs, -_learningRate);
        return false;
    }

    /// <summary>Repeats the examples until all answers are right.</summary>
    /// <returns>The rounds needed, or null if maxRounds was not enough.</returns>
    public int? Train(IReadOnlyList<(double[] Inputs, TClass Expected)> examples, int maxRounds)
    {
        for (int round = 1; round <= maxRounds; round++)
        {
            // Count, not All: every example has to be seen in every round.
            if (examples.Count(e => Learn(e.Inputs, e.Expected)) == examples.Count)
            {
                return round;
            }
        }
        return null;
    }
}
