#pragma once
#include "ndarray.hpp"
#include <memory>

// Internal strict elementwise kernels (not exposed to Python)
std::shared_ptr<NDArray> add(
    const std::shared_ptr<NDArray>& a,
    const std::shared_ptr<NDArray>& b
);

// Internal strict elementwise kernels (not exposed to Python)
std::shared_ptr<NDArray> mul(
    const std::shared_ptr<NDArray>& a,
    const std::shared_ptr<NDArray>& b
);

std::shared_ptr<NDArray> add_scalar( 
    const std::shared_ptr<NDArray>& a,
    double scalar
);

std::shared_ptr<NDArray> mul_scalar( 
    const std::shared_ptr<NDArray>& a,
    double scalar
);

void add_scalar_inplace(
    NDArray& a,
    double scalar 
);

void mul_scalar_inplace(
    NDArray& a,
    double scalar 
);

std::shared_ptr<NDArray> add_broadcast(
    const std::shared_ptr<NDArray>& a,
    const std::shared_ptr<NDArray>& b 
);

std::shared_ptr<NDArray> mul_broadcast(
    const std::shared_ptr<NDArray>& a,
    const std::shared_ptr<NDArray>& b 
);

void add_broadcast_inplace(
    NDArray& a,
    const NDArray& b
);

void mul_broadcast_inplace(
    NDArray& a,
    const NDArray& b
);


double sum(const NDArray& a);

double mean(const NDArray& a);

double max(const NDArray& a);

double min(const NDArray& a);

double dot(
    const NDArray& a,
    const NDArray& b
);

std::shared_ptr<NDArray> matvec(
    const NDArray& A,
    const NDArray& x
);
