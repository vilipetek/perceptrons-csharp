// Three small networks, each solving something the previous one cannot.

using Demo;
using Perceptrons;

LearnNand();
FailAtXor();
ReadDigits();
SolveXor();

static void LearnNand()
{
    Title("1. One neuron learns NAND");
    (double[] Inputs, bool Expected)[] nand =
        [([0, 0], true), ([0, 1], true), ([1, 0], true), ([1, 1], false)];

    var perceptron = new BinaryPerceptron(2);
    for (int round = 1; round <= 100; round++)
    {
        int right = nand.Count(e => perceptron.Learn(e.Inputs, e.Expected));
        Console.WriteLine($"Round {round}: {right} of 4 right, now weights " +
                          $"{perceptron.Weights[0]} and {perceptron.Weights[1]}, " +
                          $"bias {perceptron.Bias}");
        if (right == nand.Length)
        {
            break;
        }
    }

    Console.WriteLine();
    foreach (var (inputs, _) in nand)
    {
        Console.WriteLine($"  {inputs[0]} NAND {inputs[1]} = {(perceptron.Predict(inputs) ? 1 : 0)}");
    }
}

static void FailAtXor()
{
    Title("2. The same neuron cannot learn XOR");
    (double[], bool)[] xor = [([0, 0], false), ([0, 1], true), ([1, 0], true), ([1, 1], false)];

    int? rounds = new BinaryPerceptron(2).Train(xor, 1000);
    Console.WriteLine(rounds == null
        ? "Still wrong after 1000 rounds: no straight line separates the two answers."
        : $"Learned in {rounds} rounds.");
}

static void ReadDigits()
{
    Title("3. Ten neurons read digits");
    (double[], int)[] clean = Enumerable.Range(0, 10).Select(d => (Digits.Pixels(d), d)).ToArray();

    var beginner = new MulticlassPerceptron<int>(Digits.PixelCount);
    int? rounds = beginner.Train(clean, 100);
    Console.WriteLine($"The beginner learned ten clean 5x7 digits in {rounds} rounds.");

    // The same neurons, but every lesson has up to 6 flipped pixels.
    var practised = new MulticlassPerceptron<int>(Digits.PixelCount);
    var lessons = new Random(1);
    for (int i = 0; i < 20_000; i++)
    {
        int digit = i % 10;
        practised.Learn(Digits.Flip(Digits.Pixels(digit), lessons.Next(7), lessons), digit);
    }
    Console.WriteLine("The practised one learned from 20,000 pictures with up to 6 flipped pixels.");
    Console.WriteLine("Now both get new pictures with 4 of the 35 pixels flipped:\n");

    var random = new Random(3);
    double[][] noisy = Enumerable.Range(0, 10).Select(d => Digits.Flip(Digits.Pixels(d), 4, random))
                                 .ToArray();
    for (int row = 0; row < Digits.Height; row++)
    {
        Console.WriteLine("  " + string.Join("   ", noisy.Select(p => Digits.Row(p, row))));
    }
    Console.WriteLine();
    foreach (var (name, perceptron) in new[] { ("beginner", beginner), ("practised", practised) })
    {
        Console.WriteLine("  " + string.Join("   ", noisy.Select((p, d) =>
        {
            int answer = perceptron.Predict(p);
            return answer == d ? $"  {answer}  " : $"{answer} (!)";
        })) + $"   {name}");
    }

    Console.WriteLine("\nRight answers in 1000 tries per digit:\n");
    Console.WriteLine("Pixels flipped   Beginner   Practised");
    foreach (int flips in new[] { 0, 2, 4, 6, 8 })
    {
        int beginnerRight = 0, practisedRight = 0;
        for (int i = 0; i < 10_000; i++)
        {
            int digit = i % 10;
            double[] picture = Digits.Flip(Digits.Pixels(digit), flips, random);
            beginnerRight += beginner.Predict(picture) == digit ? 1 : 0;
            practisedRight += practised.Predict(picture) == digit ? 1 : 0;
        }
        Console.WriteLine($"{flips,14}   {beginnerRight / 10_000.0,8:0%}   {practisedRight / 10_000.0,9:0%}");
    }
}

static void SolveXor()
{
    Title("4. A hidden layer solves XOR");
    (double[] Inputs, double[] Expected)[] xor =
        [([0, 0], [0]), ([0, 1], [1]), ([1, 0], [1]), ([1, 1], [0])];

    var network = new Network(new Random(1), 2, 4, 1);
    Console.WriteLine("Output for each input while learning:\n");
    Console.WriteLine(" Round   0^0   0^1   1^0   1^1   worst error");
    const int step = 200;
    for (int round = 0; ; round += step)
    {
        double[] outputs = xor.Select(e => network.Compute(e.Inputs)[0]).ToArray();
        double worst = network.WorstError(xor);
        Console.WriteLine($"{round,6}  {string.Join("  ", outputs.Select(o => $"{o:0.00}"))}   {worst:0.00}");
        if (worst <= 0.1 || round >= 10_000)
        {
            break;
        }
        for (int i = 0; i < step; i++)
        {
            foreach (var (inputs, expected) in xor)
            {
                network.Learn(inputs, expected);
            }
        }
    }
}

static void Title(string text)
{
    Console.WriteLine($"\n{text}\n{new string('-', text.Length)}");
}
