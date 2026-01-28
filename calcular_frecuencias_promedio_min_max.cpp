#include "calcular_frecuencias_promedio_min_max.h"
#include <iostream>

void calcular_tabla_frecuencias(const int* datos, int inicio, int fin, int* frecuencias)
{
    for (int i = inicio; i < fin; ++i)
    {
        frecuencias[datos[i]]++;
    }
}

void clacular_promedio(const int* datos, int inicio, int fin, double* suma)
{
    *suma = 0.0;
    for (int i = inicio; i < fin; ++i)
    {
        *suma += datos[i];
    }
}

void calcular_minimo_maximo(const int* datos, int inicio, int fin, int* minimo, int* maximo)
{
    *minimo = datos[inicio];
    *maximo = datos[inicio];
    for (int i = inicio; i < fin; ++i)
    {
        if (datos[i] < *minimo)
            *minimo = datos[i];
        if (datos[i] > *maximo)
            *maximo = datos[i];
    }
}