namespace Perceptrons.Tests;

public class NetworkTests
{
    private static readonly (double[], double[])[] Xor =
        [([0, 0], [0]), ([0, 1], [1]), ([1, 0], [1]), ([1, 1], [0])];

    [Fact]
    public void LearnsXor()
    {
        var network = new Network(new Random(1), 2, 4, 1);

        Assert.NotNull(network.Train(Xor, maxRounds: 10_000));

        Assert.InRange(network.WorstError(Xor), 0, 0.1);
    }

    [Fact]
    public void GivesUpOnXorWithoutHiddenLayer()
    {
        Assert.Null(new Network(new Random(1), 2, 1).Train(Xor, maxRounds: 10_000));
    }

    [Fact]
    public void SameSeedGivesSameNetwork()
    {
        var first = new Network(new Random(5), 2, 3, 1);
        var second = new Network(new Random(5), 2, 3, 1);

        Assert.Equal(first.Compute(1, 0), second.Compute(1, 0));
    }

    [Fact]
    public void WorstErrorIsTheLargestDifferenceInEitherDirection()
    {
        // Without weights and bias, the output is always 0.5.
        var network = new Network(new Random(1), 1, 1);
        Array.Clear(network.Layers[0].Weights);
        Array.Clear(network.Layers[0].Biases);

        Assert.Equal(0.5, network.WorstError([([1], [0.3]), ([1], [1])]));
    }

    [Fact]
    public void WithoutExamplesThereIsNothingToLearn()
    {
        Assert.Equal(1, new Network(new Random(1), 2, 4, 1).Train([], maxRounds: 10));
    }

    [Fact]
    public void RejectsWrongInputCount()
    {
        var network = new Network(new Random(1), 2, 4, 1);

        Assert.Throws<ArgumentException>(() => network.Compute(1));
    }

    [Fact]
    public void RejectsWrongOutputCount()
    {
        var network = new Network(new Random(1), 2, 4, 1);

        Assert.Throws<ArgumentException>(() => network.Learn([1, 0], [1, 0]));
        Assert.Throws<ArgumentException>(() => network.WorstError([([1, 0], [1, 0])]));
    }

    [Fact]
    public void NeedsAtLeastOneLayer()
    {
        Assert.Throws<ArgumentException>(() => new Network(new Random(1), 2));
    }
}
