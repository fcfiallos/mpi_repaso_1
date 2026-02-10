#include <iostream>
#include <vector>
#include <cmath>
#include <mpi.h>
#include <fmt/core.h>
#include <random>
#include <algorithm>
#include <limits>
#include <cstring>
#include <memory>

#define NUM_PUNTOS 10000000
#define NUM_CENTROS 100
#define DIMENSIONES 3

void calcular_indices_cercanos(const float *puntos, const float *centros, int *indices_cercanos, int num_puntos, int num_centros, int dimensiones)
{
    for (int i = 0; i < num_puntos; ++i)
    {
        float min_distancia = std::numeric_limits<float>::max();
        int indice_cercano = -1;

        for (int j = 0; j < num_centros; ++j)
        {
            float distancia = 0.0f;
            for (int d = 0; d < dimensiones; ++d)
            {
                float diff = puntos[i * dimensiones + d] - centros[j * dimensiones + d];
                distancia += diff * diff;
            }

            if (distancia < min_distancia)
            {
                min_distancia = distancia;
                indice_cercano = j;
            }
        }
        indices_cercanos[i] = indice_cercano;
    }
}

std::vector<std::vector<double>> generar_puntos_aleatorios(int num_puntos, int dimensiones, int rank)
{
    std::vector<std::vector<double>> puntos(num_puntos, std::vector<double>(dimensiones));
    std::mt19937 gen(rank); 
    std::uniform_real_distribution<> dis(0.0, 100.0);

    for (auto &punto : puntos)
    {
        for (auto &coord : punto)
        {
            coord = dis(gen);
        }
    }
    return puntos;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    int padding = 0;
    int rows_per_proc;
    int row_alloc = NUM_PUNTOS;
    if (NUM_PUNTOS % nprocs != 0)
    {
        int delta = std::ceil(NUM_PUNTOS * 1.0 / nprocs);
        padding = delta / nprocs;
        row_alloc = delta + NUM_PUNTOS;
    }
    rows_per_proc = row_alloc / nprocs;

    // Buffers para envío (solo rank 0)
    std::unique_ptr<float[]> puntos_send_buffer;
    std::unique_ptr<float[]> centros_flat(new float[NUM_CENTROS * DIMENSIONES]);
    
    // Buffers locales para recepción
    std::unique_ptr<float[]> puntos_local(new float[rows_per_proc * DIMENSIONES]);
    std::unique_ptr<int[]> indices_cercanos_flat(new int[rows_per_proc]);
    
    // Buffer para gather (solo rank 0)
    std::unique_ptr<int[]> indices_cercanos_global;

    if (rank == 0)
    {
        puntos_send_buffer.reset(new float[NUM_PUNTOS * DIMENSIONES]);
        indices_cercanos_global.reset(new int[NUM_PUNTOS]);

        auto puntos = generar_puntos_aleatorios(NUM_PUNTOS, DIMENSIONES, rank);
        auto centros = generar_puntos_aleatorios(NUM_CENTROS, DIMENSIONES, rank + 1);

        // Llenar buffer de envío con todos los puntos
        for (int i = 0; i < NUM_PUNTOS; ++i)
        {
            for (int d = 0; d < DIMENSIONES; ++d)
            {
                puntos_send_buffer[i * DIMENSIONES + d] = static_cast<float>(puntos[i][d]);
            }
        }

        // Llenar buffer de centros
        for (int j = 0; j < NUM_CENTROS; ++j)
        {
            for (int d = 0; d < DIMENSIONES; ++d)
            {
                centros_flat[j * DIMENSIONES + d] = static_cast<float>(centros[j][d]);
            }
        }

        std::memset(indices_cercanos_global.get(), -1, NUM_PUNTOS * sizeof(int));
        fmt::println("parametros: NUM_PUNTOS={}, NUM_CENTROS={}, DIMENSIONES={}, nprocs={}, padding={}", 
                     NUM_PUNTOS, NUM_CENTROS, DIMENSIONES, nprocs, padding);
    }

    // Broadcast de centros a todos los procesos
    MPI_Bcast(centros_flat.get(), NUM_CENTROS * DIMENSIONES, MPI_FLOAT, 0, MPI_COMM_WORLD);

    // Scatter de puntos: reparte datos de rank 0 a todos
    MPI_Scatter(puntos_send_buffer.get(), rows_per_proc * DIMENSIONES, MPI_FLOAT, 
                puntos_local.get(), rows_per_proc * DIMENSIONES, MPI_FLOAT, 0, MPI_COMM_WORLD);

    // Calcular índices cercanos para este proceso
    calcular_indices_cercanos(puntos_local.get(), centros_flat.get(), indices_cercanos_flat.get(), 
                              rows_per_proc, NUM_CENTROS, DIMENSIONES);

    // Gather: recolecta resultados en rank 0
    MPI_Gather(indices_cercanos_flat.get(), rows_per_proc, MPI_INT, 
               indices_cercanos_global.get(), rows_per_proc, MPI_INT, 0, MPI_COMM_WORLD);

    if (rank == 0)
    {
        fmt::print("Primeros 10 índices de centros cercanos:\n");
        for (int i = 0; i < 10; ++i)
        {
            fmt::print("{} ", indices_cercanos_global[i]);
        }
        fmt::print("\n");
    }

    MPI_Finalize();
    return 0;
}