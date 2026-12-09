.PHONY: FORCE

all: pdf/balboapp.pdf

pdf/balboapp.pdf: FORCE
	mkdir -p pdf
	./latexrun balboapp.tex
	mv balboapp.pdf pdf/balboapp.pdf

.PHONY: clean
clean:
	./latexrun --clean-all
