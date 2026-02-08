#include "ops.hpp"
#include <stdexcept>
#include <limits>
#include <immintrin.h> 

double dot(const NDArray& a, const NDArray& b) {
    if (a.ndim() != 1 || b.ndim() != 1) {
        throw std::runtime_error("dot: both operands must be 1-D");
    }

    if (a.size() != b.size()) {
        throw std::runtime_error("dot: size mismatch");
    }

    const double* pa = a.data();
    const double* pb = b.data();
    size_t n = a.size();

    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) {
        acc += pa[i] * pb[i];
    }
    return acc;
}

std::shared_ptr<NDArray> matvec(
    const NDArray& A,
    const NDArray& x
) {
    if (A.ndim() != 2 || x.ndim() != 1) {
        throw std::runtime_error("matvec: A must be 2-D, x must be 1-D");
    }

    size_t M = A.shape()[0];
    size_t N = A.shape()[1];

    if (x.shape()[0] != N) {
        throw std::runtime_error("matvec: shape mismatch");
    }

    auto y = std::make_shared<NDArray>(
        std::vector<size_t>{M}
    );

    const double* pa = A.data();
    const double* px = x.data();
    double* py = y->data();

    size_t row_stride = A.strides()[0];
    size_t col_stride = A.strides()[1];

    for (size_t i = 0; i < M; ++i) {
        double acc = 0.0;
        size_t base = i * row_stride;
        for (size_t j = 0; j < N; ++j) {
            acc += pa[base + j * col_stride] * px[j];
        }
        py[i] = acc;
    }

    return y;
}


double sum (const NDArray& a)
{
	const double* p = a.data();
	size_t n = a.size();

	double acc = 0.0;
	for(size_t i=0;i<n;i++)
	{
		acc += p[i];
	}
	return acc;
}

double mean(const NDArray& a) {
    if (a.size() == 0) {
        throw std::runtime_error("mean of empty array");
    }
    return sum(a) / static_cast<double>(a.size());
}

double max(const NDArray& a) {
    if (a.size() == 0) {
        throw std::runtime_error("max of empty array");
    }

    const double* p = a.data();
    size_t n = a.size();

    double m = p[0];
    for (size_t i = 1; i < n; ++i) {
        if (p[i] > m) m = p[i];
    }
    return m;
}

double min(const NDArray& a) {
    if (a.size() == 0) {
        throw std::runtime_error("min of empty array");
    }

    const double* p = a.data();
    size_t n = a.size();

    double m = p[0];
    for (size_t i = 1; i < n; ++i) {
        if (p[i] < m) m = p[i];
    }
    return m;
}

static inline size_t out_size(size_t a, size_t b) {
    if (a == b) return a;
    if (a == 1) return b;
    if (b == 1) return a;
    throw std::runtime_error("Broadcasting error: incompatible sizes");
}

std::shared_ptr<NDArray> add_broadcast(
    const std::shared_ptr<NDArray>& a,
    const std::shared_ptr<NDArray>& b
) {
    size_t na = a->size();
    size_t nb = b->size();
    size_t n  = out_size(na, nb);

    auto out = std::make_shared<NDArray>(std::vector<size_t>{n});

    const double* pa = a->data();
    const double* pb = b->data();
    double* po = out->data();

    size_t i = 0;

    // SIMD loop: 4 doubles per iteration
    if (na != 1 && nb != 1) {
        for (; i + 3 < n; i += 4) {
            __m256d va = _mm256_loadu_pd(pa + i);
            __m256d vb = _mm256_loadu_pd(pb + i);
            __m256d vc = _mm256_add_pd(va, vb);
            _mm256_storeu_pd(po + i, vc);
        }
    }
    else if (na == 1) {
        __m256d va = _mm256_set1_pd(pa[0]);
        for (; i + 3 < n; i += 4) {
            __m256d vb = _mm256_loadu_pd(pb + i);
            __m256d vc = _mm256_add_pd(va, vb);
            _mm256_storeu_pd(po + i, vc);
        }
    }
    else { // nb == 1
        __m256d vb = _mm256_set1_pd(pb[0]);
        for (; i + 3 < n; i += 4) {
            __m256d va = _mm256_loadu_pd(pa + i);
            __m256d vc = _mm256_add_pd(va, vb);
            _mm256_storeu_pd(po + i, vc);
        }
    }

    // Tail loop (scalar cleanup)
    for (; i < n; ++i) {
        po[i] = pa[(na == 1) ? 0 : i] + pb[(nb == 1) ? 0 : i];
    }

    return out;
}


std::shared_ptr<NDArray> mul_broadcast(
    const std::shared_ptr<NDArray>& a,
    const std::shared_ptr<NDArray>& b
) 
{
    size_t na = a->size();
    size_t nb = b->size();
    size_t n = out_size(na, nb);

    auto out = std::make_shared<NDArray>(std::vector<size_t>{n});

    const double* pa = a->data();
    const double* pb = b->data();
    double* po = out->data();

    for (size_t i = 0; i < n; ++i) {
        double va = pa[(na == 1) ? 0 : i];
        double vb = pb[(nb == 1) ? 0 : i];
        po[i] = va * vb;
    }

    return out;
}

void add_broadcast_inplace(
    NDArray& a,
    const NDArray& b
) {
    size_t na = a.size();
    size_t nb = b.size();

    if (!(nb == 1 || nb == na)) {
        throw std::runtime_error("Broadcasting error in inplace add");
    }

    double* pa = a.data();
    const double* pb = b.data();

    for (size_t i = 0; i < na; ++i) {
        pa[i] += pb[(nb == 1) ? 0 : i];
    }
}

void mul_broadcast_inplace(
    NDArray& a,
    const NDArray& b
) {
    size_t na = a.size();
    size_t nb = b.size();

    if (!(nb == 1 || nb == na)) {
        throw std::runtime_error("Broadcasting error in inplace mul");
    }

    double* pa = a.data();
    const double* pb = b.data();

    for (size_t i = 0; i < na; ++i) {
        pa[i] *= pb[(nb == 1) ? 0 : i];
    }
}

std::shared_ptr<NDArray> add(const std::shared_ptr<NDArray>&a,const std::shared_ptr<NDArray>&b)
{
	if (a->size() != b->size())
	{
		throw std::runtime_error("Size mismtach in addition");
	}

	auto out = std::make_shared<NDArray>(std::vector<size_t>{a->size()});

	const double* pa = a->data();
	const double* pb = b->data();
	double* po = out->data();

	size_t n = a->size();
	for (size_t i=0;i<n;i++)
	{
		po[i] = pa[i] + pb[i];
	}

	return out;
}

std::shared_ptr<NDArray> mul(const std::shared_ptr<NDArray>&a,const std::shared_ptr<NDArray>&b)
{
	if (a->size() != b->size())
	{
		throw std::runtime_error("Size mismtach in addition");
	}

	auto out = std::make_shared<NDArray>(std::vector<size_t>{a->size()});

	const double* pa = a->data();
	const double* pb = b->data();
	double* po = out->data();

	size_t n = a->size();
	for (size_t i=0;i<n;i++)
	{
		po[i] = pa[i]*pb[i];
	}

	return out;
}


std::shared_ptr<NDArray> add_scalar(
	const std::shared_ptr<NDArray>& a,
	double scalar 
){
	auto out = std::make_shared<NDArray>(std::vector<size_t>{a->size()});

	const double* pa = a->data();
	double* po = out->data();

	size_t n = a->size();
	for (size_t i=0;i<n;i++)
	{
		po[i] = pa[i] + scalar;
	}
	return out;
}

std::shared_ptr<NDArray> mul_scalar(
	const std::shared_ptr<NDArray>& a,
	double scalar 
){
	auto out = std::make_shared<NDArray>(std::vector<size_t>{a->size()});

	const double* pa = a->data();
	double* po = out->data();

	size_t n = a->size();
	for (size_t i=0;i<n;i++)
	{
		po[i] = pa[i]*scalar;
	}
	return out;
}

void add_scalar_inplace (
	NDArray& a,
	double scalar 
)
{
	double* p = a.data();
	size_t n = a.size();

	for(size_t i=0;i<n;i++)
	{
		p[i] += scalar;
	}
}

void mul_scalar_inplace (
	NDArray& a,
	double scalar 
)
{
	double* p = a.data();
	size_t n = a.size();

	for(size_t i=0;i<n;i++)
	{
		p[i] *= scalar;
	}
}