namespace Perceptrons;

internal static class Vector
{
    public static double Dot(double[] a, double[] b)
    {
        CheckLength(a, b);
        double sum = 0;
        for (int i = 0; i < a.Length; i++)
        {
            sum += a[i] * b[i];
        }
        return sum;
    }

    /// <summary>target += values * scale</summary>
    public static void AddScaled(double[] target, double[] values, double scale)
    {
        CheckLength(target, values);
        for (int i = 0; i < target.Length; i++)
        {
            target[i] += values[i] * scale;
        }
    }

    private static void CheckLength(double[] a, double[] b)
    {
        if (a.Length != b.Length)
        {
            throw new ArgumentException($"Expected {a.Length} inputs but got {b.Length}");
        }
    }
}
