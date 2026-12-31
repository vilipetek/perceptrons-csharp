namespace Perceptrons.Tests;

public class BinaryPerceptronTests
{
    private static readonly (double[], bool)[] Nand =
        [([0, 0], true), ([0, 1], true), ([1, 0], true), ([1, 1], false)];

    private static readonly (double[], bool)[] Xor =
        [([0, 0], false), ([0, 1], true), ([1, 0], true), ([1, 1], false)];

    [Theory]
    [InlineData(0, 0, true)]
    [InlineData(0, 1, true)]
    [InlineData(1, 0, true)]
    [InlineData(1, 1, false)]
    public void LearnsNand(double a, double b, bool expected)
    {
        var perceptron = new BinaryPerceptron(2);

        Assert.NotNull(perceptron.Train(Nand, maxRounds: 100));

        Assert.Equal(expected, perceptron.Predict(a, b));
    }

    [Fact]
    public void NandWeightsAreExactWholeNumbers()
    {
        var perceptron = new BinaryPerceptron(2);

        perceptron.Train(Nand, maxRounds: 100);

        Assert.Equal([-2, -1], perceptron.Weights);
        Assert.Equal(3, perceptron.Bias);
    }

    [Fact]
    public void GivesUpOnXor()
    {
        Assert.Null(new BinaryPerceptron(2).Train(Xor, maxRounds: 1000));
    }

    [Fact]
    public void NeedsAtLeastOneInput()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new BinaryPerceptron(0));
    }

    [Fact]
    public void RejectsWrongInputCount()
    {
        Assert.Throws<ArgumentException>(() => new BinaryPerceptron(2).Predict(1));
    }
}
