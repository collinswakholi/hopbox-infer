// Bind only the native OpenCV graph solver omitted by the Rust crate.
#include <cstdint>
#include <opencv2/core.hpp>
#include <opencv2/imgproc/detail/gcgraph.hpp>

struct Edge
{
    int32_t i, j;
    double weight;
};
static_assert(sizeof(Edge) == 16);
// Draw from the same deterministic native generator used by the reference.
extern "C" void hopbox_cluster_draws(uint32_t *first, double *fractions) noexcept
{
    cv::RNG rng(0);
    for (int s = 0; s < 2; ++s)
    {
        first[s] = unsigned(rng);
        for (int i = 0; i < 12; ++i)
            fractions[12 * s + i] = double(rng);
    }
}
extern "C" int hopbox_solve_band(int count, const double *terminals, int links, const Edge *edges,
                                 uint8_t *foreground) noexcept
{
    try
    {
        cv::detail::GCGraph<double> graph(count, 2 * links);
        for (int i = 0; i < count; ++i)
        {
            graph.addVtx();
            graph.addTermWeights(i, terminals[2 * i], terminals[2 * i + 1]);
        }
        for (int k = 0; k < links; ++k)
        {
            const auto &e = edges[k];
            graph.addEdges(e.i, e.j, e.weight, e.weight);
        }
        graph.maxFlow();
        for (int i = 0; i < count; ++i)
            foreground[i] = graph.inSourceSegment(i);
        return 0;
    }
    catch (const std::bad_alloc &)
    {
        return -2;
    }
    catch (...)
    {
        return -1;
    }
}
