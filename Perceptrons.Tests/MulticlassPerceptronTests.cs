namespace Perceptrons.Tests;

public class MulticlassPerceptronTests
{
    [Fact]
    public void SortsHexadecimalDigitsIntoFourRanges()
    {
        // The inputs are the four bits of each digit from 0 to F.
        string[] ranges = ["0 to 3", "4 to 7", "8 to B", "C to F"];
        (double[] Bits, string Range)[] digits = Enumerable.Range(0, 16)
            .Select(d => (new double[] { d >> 3 & 1, d >> 2 & 1, d >> 1 & 1, d & 1 }, ranges[d / 4]))
            .ToArray();
        var perceptron = new MulticlassPerceptron<string>(4);

        Assert.NotNull(perceptron.Train(digits, maxRounds: 100));

        Assert.All(digits, d => Assert.Equal(d.Range, perceptron.Predict(d.Bits)));
    }

    [Fact]
    public void MistakeMovesBothClasses()
    {
        // With an input of 0, only the biases count.
        var perceptron = new MulticlassPerceptron<string>(1);
        perceptron.Learn([0], "a"); // the only class, so no mistake: a = 0
        perceptron.Learn([0], "b"); // mistake: a = -1, b = 1
        perceptron.Learn([0], "c"); // mistake: b = 0, c = 1

        // If b had stayed at 1, it would still win.
        Assert.Equal("c", perceptron.Predict(0));
    }

    [Fact]
    public void NeedsAtLeastOneInput()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new MulticlassPerceptron<string>(0));
    }

    [Fact]
    public void CannotPredictBeforeLearning()
    {
        var perceptron = new MulticlassPerceptron<int>(2);

        Assert.Throws<InvalidOperationException>(() => perceptron.Predict(0, 0));
    }

    [Fact]
    public void RejectedExampleDoesNotAddAClass()
    {
        var perceptron = new MulticlassPerceptron<string>(2);

        Assert.Throws<ArgumentException>(() => perceptron.Learn([1], "cat"));

        // Still knows no class at all, so it cannot answer "cat".
        Assert.Throws<InvalidOperationException>(() => perceptron.Predict(1, 1));
    }
}
