# Use Python 3.9 slim image as base
FROM python:3.9-slim

WORKDIR /workspace/spec-cxr

# Install linux packages
RUN apt-get update && apt-get install -y gnupg
RUN apt-get install -y --no-install-recommends \
        zsh \
        vim \
        tmux \
        sudo \
        git \
        wget \
        curl && \
    rm -rf /var/lib/apt/lists/*

# Set locale
ENV LANG C.UTF-8
ENV LC_ALL C.UTF-8

# Copy requirements first for better caching
COPY requirements.txt /tmp/requirements.txt

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /tmp/requirements.txt && \
    pip install --no-cache-dir rootutils
RUN rm /tmp/requirements.txt

# Set up zsh and oh-my-zsh
RUN chsh -s $(which zsh) root
RUN sh -c "$(curl -fsSL https://raw.githubusercontent.com/ohmyzsh/ohmyzsh/master/tools/install.sh)" "" --unattended
RUN git clone https://github.com/zsh-users/zsh-autosuggestions ${ZSH_CUSTOM:-~/.oh-my-zsh/custom}/plugins/zsh-autosuggestions && \
    git clone https://github.com/zsh-users/zsh-syntax-highlighting.git ${ZSH_CUSTOM:-~/.oh-my-zsh/custom}/plugins/zsh-syntax-highlighting
RUN sed -i 's/robbyrussell/agnoster/g' ~/.zshrc

CMD [ "zsh" ]
