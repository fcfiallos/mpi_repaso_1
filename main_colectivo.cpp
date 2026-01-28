#include <iostream>
#include <fmt/core.h>
#include <mpi.h>
#include <fstream>
#include <string>
#include <vector>
#include <memory>
#include "calcular_frecuencias_promedio_min_max.h"

std::vector<int> read_file()
{
    std::fstream fs("datos.txt", std::ios::in);
    std::string line;
    std::vector<int> ret;
    while (std::getline(fs, line))
    {
        ret.push_back(std::stoi(line));
    }
    fs.close();
    return ret;
}
int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, nproc;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nproc);

    int padding = 0;
    int row_alloc;
    int row_per_proc;

    std::unique_ptr<int[]> datos_buffer;
    std::unique_ptr<int[]> frecuencias_buffer;
    std::unique_ptr<double[]> promedios_buffer;
    std::unique_ptr<int[]> minimos_buffer;
    std::unique_ptr<int[]> maximos_buffer;

    std::unique_ptr<int[]> frecuencias_local;
    std::unique_ptr<double[]> promedios_local;
    std::unique_ptr<int[]> minimos_local;
    std::unique_ptr<int[]> maximos_local;
    std::vector<int> datos;
    // lectura y distribucion de datos
    if (rank == 0)
    {
        datos = read_file();
        fmt::print("Datos leidos correctamente {}.\n", datos.size());

        row_alloc = datos.size();
        fmt::print("Cantidad de datos leidos: {}\n", datos.size());
        if (datos.size() % nproc != 0)
        {
            int delta = std::ceil(datos.size() * 1.0 / nproc);
            row_alloc = delta * nproc;
            padding = row_alloc - datos.size();
            fmt::print("Padding: {}, Row alloc: {}\n", padding, row_alloc);
        }
        row_per_proc = row_alloc / nproc;
        datos.resize(row_alloc, 0);
        datos_buffer = std::make_unique<int[]>(row_alloc);
        std::memcpy(datos_buffer.get(), datos.data(), sizeof(int) * row_alloc);
        frecuencias_buffer = std::make_unique<int[]>(101 * nproc);
        promedios_buffer = std::make_unique<double[]>(nproc);
        minimos_buffer = std::make_unique<int[]>(nproc);
        maximos_buffer = std::make_unique<int[]>(nproc);
    }

    // Broadcast de variables de control a todos los procesos
    MPI_Bcast(&row_alloc, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&row_per_proc, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&padding, 1, MPI_INT, 0, MPI_COMM_WORLD);
    
    // Allocar buffer local en todos los procesos para Scatter
    std::unique_ptr<int[]> datos_local = std::make_unique<int[]>(row_per_proc);
    
    // Scatter: distribuir datos a cada proceso (solo su porción)
    MPI_Scatter(rank == 0 ? datos_buffer.get() : nullptr, row_per_proc, MPI_INT,
                datos_local.get(), row_per_proc, MPI_INT, 0, MPI_COMM_WORLD);
    
    fmt::print("Proceso {} recibio {} datos.\n", rank, row_per_proc);
    // calculos locales usando comunicacion colectiva
    frecuencias_local =  std::make_unique<int[]>(101);
    std::memset(frecuencias_local.get(), 0, sizeof(int) * 101);
    promedios_local = std::make_unique<double[]>(1);
    std::memset(promedios_local.get(), 0, sizeof(double));
    minimos_local = std::make_unique<int[]>(1);
    std::memset(minimos_local.get(), 0, sizeof(int));
    maximos_local = std::make_unique<int[]>(1);
    std::memset(maximos_local.get(), 0, sizeof(int));

    // Cada proceso calcula sobre su porción local (0 a row_per_proc)
    calcular_tabla_frecuencias(datos_local.get(), 0, row_per_proc, frecuencias_local.get());
    clacular_promedio(datos_local.get(), 0, row_per_proc, promedios_local.get());
    calcular_minimo_maximo(datos_local.get(), 0, row_per_proc, minimos_local.get(), maximos_local.get());
    
    // Allocar buffers de resultado en rank 0
    if (rank == 0)
    {
        frecuencias_buffer = std::make_unique<int[]>(101);
        promedios_buffer = std::make_unique<double[]>(1);
        minimos_buffer = std::make_unique<int[]>(1);
        maximos_buffer = std::make_unique<int[]>(1);
    }
    
    // recoleccion de resultados usando comunicacion colectiva (MPI_Reduce)
    MPI_Reduce(frecuencias_local.get(), frecuencias_buffer.get(), 101, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(promedios_local.get(), promedios_buffer.get(), 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(minimos_local.get(), minimos_buffer.get(), 1, MPI_INT, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(maximos_local.get(), maximos_buffer.get(), 1, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);
    
    // Impresión de resultados finales
    if (rank == 0)
    {
        fmt::print("Tabla de frecuencias:\n");
        for (int i = 0; i <= 100; ++i)
        {
            // restar padding de frecuencias si es necesario
            if (i == 0)
                frecuencias_buffer[i] -= padding;
            if (frecuencias_buffer[i] > 0)
                fmt::print("Valor {}: {}\n", i, frecuencias_buffer[i]);
        }
        
        double promedio_final = promedios_buffer[0] / (row_alloc - padding);
        fmt::print("Promedio final: {:.2f}\n", promedio_final);
        // Restar padding de ceros si es necesario
        fmt::print("Minimo final: {}\n", minimos_buffer[0]);
        fmt::print("Maximo final: {}\n", maximos_buffer[0]);
    }
    MPI_Finalize();
    return 0;
}
