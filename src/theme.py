"""Theme configuration and styling system."""

# Theme Configuration
THEMES = {
    "light": {
        # Core Colors
        "primary": "#2E86AB",  # Professional Blue
        "secondary": "#A23B72",  # Elegant Purple
        "accent": "#F18F01",  # Vibrant Orange
        "success": "#06D6A0",  # Fresh Green
        "warning": "#FFB703",  # Attention Yellow
        "error": "#EF476F",  # Alert Red
        "background": "#F8F9FA",  # Light Gray
        "surface": "#FFFFFF",  # White
        "text": "#212529",  # Dark Gray
        "text_secondary": "#6C757D",  # Medium Gray
        # Gradients
        "gradient_primary": "linear-gradient(135deg, #2E86AB 0%, #A23B72 100%)",
        "gradient_accent": "linear-gradient(135deg, #F18F01 0%, #FFB703 100%)",
    },
    "dark": {
        # Core Colors
        "primary": "#4EA8DE",  # Bright Blue
        "secondary": "#C77DFF",  # Bright Purple
        "accent": "#FFB703",  # Bright Orange
        "success": "#06D6A0",  # Fresh Green
        "warning": "#FFB703",  # Attention Yellow
        "error": "#EF476F",  # Alert Red
        "background": "#1A1A2E",  # Dark Blue-Gray
        "surface": "#16213E",  # Darker Blue-Gray
        "text": "#E8E8E8",  # Light Gray
        "text_secondary": "#A0A0A0",  # Medium Gray
        # Gradients
        "gradient_primary": "linear-gradient(135deg, #4EA8DE 0%, #C77DFF 100%)",
        "gradient_accent": "linear-gradient(135deg, #FFB703 0%, #F18F01 100%)",
    },
}

# Typography
TYPOGRAPHY = {
    "font_family_heading": "'Inter', sans-serif",
    "font_family_body": "'Open Sans', sans-serif",
    "font_family_code": "'Fira Code', monospace",
    # Font Sizes
    "font_size_h1": "2.5rem",  # 40px
    "font_size_h2": "2rem",  # 32px
    "font_size_h3": "1.75rem",  # 28px
    "font_size_h4": "1.5rem",  # 24px
    "font_size_h5": "1.25rem",  # 20px
    "font_size_h6": "1rem",  # 16px
    "font_size_body": "1rem",  # 16px
    "font_size_small": "0.875rem",  # 14px
    "font_size_caption": "0.75rem",  # 12px
    # Font Weights
    "font_weight_light": "300",
    "font_weight_regular": "400",
    "font_weight_medium": "500",
    "font_weight_semibold": "600",
    "font_weight_bold": "700",
    # Line Heights
    "line_height_tight": "1.25",
    "line_height_normal": "1.5",
    "line_height_relaxed": "1.75",
}

# Spacing Scale (based on 4px)
SPACING = {
    "xs": "4px",
    "sm": "8px",
    "md": "12px",
    "lg": "16px",
    "xl": "24px",
    "2xl": "32px",
    "3xl": "48px",
    "4xl": "64px",
}

# Shadows
SHADOWS = {
    "sm": "0 1px 2px 0 rgba(0, 0, 0, 0.05)",
    "md": "0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06)",
    "lg": "0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05)",
    "xl": "0 20px 25px -5px rgba(0, 0, 0, 0.1), 0 10px 10px -5px rgba(0, 0, 0, 0.04)",
}

# Border Radius
BORDER_RADIUS = {
    "sm": "4px",
    "md": "8px",
    "lg": "12px",
    "xl": "16px",
    "full": "9999px",
}

# Animation Timing
ANIMATIONS = {
    "duration_fast": "150ms",
    "duration_normal": "300ms",
    "duration_slow": "500ms",
    "ease_in": "cubic-bezier(0.4, 0, 1, 1)",
    "ease_out": "cubic-bezier(0, 0, 0.2, 1)",
    "ease_in_out": "cubic-bezier(0.4, 0, 0.2, 1)",
}


def get_css(theme="light"):
    """
    Generate custom CSS for the dashboard.

    Args:
        theme: Theme name ('light' or 'dark')

    Returns:
        str: CSS string
    """
    colors = THEMES[theme]

    css = f"""
    <style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Open+Sans:wght@300;400;600;700&family=Fira+Code:wght@400;500&display=swap');

    /* Root Variables */
    :root {{
        /* Colors */
        --primary: {colors['primary']};
        --secondary: {colors['secondary']};
        --accent: {colors['accent']};
        --success: {colors['success']};
        --warning: {colors['warning']};
        --error: {colors['error']};
        --background: {colors['background']};
        --surface: {colors['surface']};
        --text: {colors['text']};
        --text-secondary: {colors['text_secondary']};

        /* Typography */
        --font-heading: {TYPOGRAPHY['font_family_heading']};
        --font-body: {TYPOGRAPHY['font_family_body']};
        --font-code: {TYPOGRAPHY['font_family_code']};

        /* Spacing */
        --space-xs: {SPACING['xs']};
        --space-sm: {SPACING['sm']};
        --space-md: {SPACING['md']};
        --space-lg: {SPACING['lg']};
        --space-xl: {SPACING['xl']};
        --space-2xl: {SPACING['2xl']};
        --space-3xl: {SPACING['3xl']};
        --space-4xl: {SPACING['4xl']};

        /* Shadows */
        --shadow-sm: {SHADOWS['sm']};
        --shadow-md: {SHADOWS['md']};
        --shadow-lg: {SHADOWS['lg']};
        --shadow-xl: {SHADOWS['xl']};

        /* Border Radius */
        --radius-sm: {BORDER_RADIUS['sm']};
        --radius-md: {BORDER_RADIUS['md']};
        --radius-lg: {BORDER_RADIUS['lg']};
        --radius-xl: {BORDER_RADIUS['xl']};
        --radius-full: {BORDER_RADIUS['full']};

        /* Animations */
        --duration-fast: {ANIMATIONS['duration_fast']};
        --duration-normal: {ANIMATIONS['duration_normal']};
        --duration-slow: {ANIMATIONS['duration_slow']};
        --ease-in: {ANIMATIONS['ease_in']};
        --ease-out: {ANIMATIONS['ease_out']};
        --ease-in-out: {ANIMATIONS['ease_in_out']};
    }}

    /* Global Styles */
    * {{
        transition: background-color var(--duration-normal) var(--ease-in-out),
                    color var(--duration-normal) var(--ease-in-out),
                    border-color var(--duration-normal) var(--ease-in-out);
    }}

    /* Body */
    body {{
        font-family: var(--font-body);
        background-color: var(--background);
        color: var(--text);
    }}

    /* Headings */
    h1, h2, h3, h4, h5, h6 {{
        font-family: var(--font-heading);
        font-weight: {TYPOGRAPHY['font_weight_bold']};
        color: var(--text);
    }}

    h1 {{ font-size: {TYPOGRAPHY['font_size_h1']}; }}
    h2 {{ font-size: {TYPOGRAPHY['font_size_h2']}; }}
    h3 {{ font-size: {TYPOGRAPHY['font_size_h3']}; }}
    h4 {{ font-size: {TYPOGRAPHY['font_size_h4']}; }}
    h5 {{ font-size: {TYPOGRAPHY['font_size_h5']}; }}
    h6 {{ font-size: {TYPOGRAPHY['font_size_h6']}; }}

    /* Streamlit Overrides */
    .stApp {{
        background-color: var(--background);
    }}

    /* Custom Scrollbar */
    ::-webkit-scrollbar {{
        width: 10px;
        height: 10px;
    }}

    ::-webkit-scrollbar-track {{
        background: var(--background);
    }}

    ::-webkit-scrollbar-thumb {{
        background: var(--primary);
        border-radius: var(--radius-full);
    }}

    ::-webkit-scrollbar-thumb:hover {{
        background: var(--secondary);
    }}

    /* Firefox Scrollbar */
    * {{
        scrollbar-width: thin;
        scrollbar-color: var(--primary) var(--background);
    }}

    /* Buttons with Ripple Effect */
    .stButton > button {{
        background: {colors['gradient_primary']};
        color: white;
        border: none;
        border-radius: var(--radius-md);
        padding: var(--space-md) var(--space-xl);
        font-weight: {TYPOGRAPHY['font_weight_semibold']};
        box-shadow: var(--shadow-md);
        transition: all var(--duration-normal) var(--ease-in-out);
        position: relative;
        overflow: hidden;
    }}

    .stButton > button::before {{
        content: "";
        position: absolute;
        top: 50%;
        left: 50%;
        width: 0;
        height: 0;
        border-radius: 50%;
        background: rgba(255, 255, 255, 0.5);
        transform: translate(-50%, -50%);
        transition: width 0.6s, height 0.6s;
    }}

    .stButton > button:active::before {{
        width: 300px;
        height: 300px;
        transition: width 0s, height 0s;
    }}

    .stButton > button:hover {{
        transform: translateY(-2px);
        box-shadow: var(--shadow-lg);
    }}

    .stButton > button:active {{
        transform: translateY(0);
        box-shadow: var(--shadow-sm);
    }}

    /* Enhanced Cards */
    .element-container {{
        background-color: var(--surface);
        border-radius: var(--radius-lg);
        padding: var(--space-lg);
        box-shadow: var(--shadow-sm);
        transition: all var(--duration-normal) var(--ease-in-out);
    }}

    .element-container:hover {{
        box-shadow: var(--shadow-md);
    }}

    /* Gradient Border Card */
    .gradient-border-card {{
        position: relative;
        background: var(--surface);
        border-radius: var(--radius-lg);
        padding: var(--space-xl);
    }}

    .gradient-border-card::before {{
        content: "";
        position: absolute;
        inset: 0;
        border-radius: var(--radius-lg);
        padding: 2px;
        background: {colors['gradient_primary']};
        -webkit-mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
        -webkit-mask-composite: xor;
        mask-composite: exclude;
    }}

    /* Animated Gradient Card */
    .animated-gradient-card {{
        background: {colors['gradient_primary']};
        background-size: 200% 200%;
        animation: gradient-shift 3s ease infinite;
        border-radius: var(--radius-lg);
        padding: var(--space-xl);
        color: white;
    }}

    @keyframes gradient-shift {{
        0% {{ background-position: 0% 50%; }}
        50% {{ background-position: 100% 50%; }}
        100% {{ background-position: 0% 50%; }}
    }}

    /* Metrics */
    [data-testid="stMetricValue"] {{
        font-size: {TYPOGRAPHY['font_size_h2']};
        font-weight: {TYPOGRAPHY['font_weight_bold']};
        color: var(--primary);
    }}

    /* Responsive Sidebar */
    [data-testid="stSidebar"] {{
        background-color: var(--surface);
        box-shadow: var(--shadow-lg);
        transition: all var(--duration-normal) var(--ease-in-out);
    }}

    [data-testid="stSidebar"] > div:first-child {{
        background-color: var(--surface);
    }}
    
    /* Sidebar collapse button */
    [data-testid="collapsedControl"] {{
        background: var(--primary) !important;
        color: white !important;
        border-radius: var(--radius-md);
        transition: all var(--duration-normal) var(--ease-out);
    }}
    
    [data-testid="collapsedControl"]:hover {{
        transform: scale(1.1);
        box-shadow: var(--shadow-lg);
    }}
    
    /* Mobile responsive sidebar */
    @media (max-width: 768px) {{
        [data-testid="stSidebar"] {{
            position: fixed;
            z-index: 999;
            height: 100vh;
        }}
        
        [data-testid="stSidebar"][aria-expanded="false"] {{
            transform: translateX(-100%);
        }}
        
        [data-testid="stSidebar"][aria-expanded="true"] {{
            transform: translateX(0);
            animation: slide-in-left 0.3s ease-out;
        }}
    }}
    
    /* Tablet responsive */
    @media (min-width: 769px) and (max-width: 1024px) {{
        [data-testid="stSidebar"] {{
            width: 250px !important;
        }}
    }}
    
    /* Desktop */
    @media (min-width: 1025px) {{
        [data-testid="stSidebar"] {{
            width: 300px !important;
        }}
    }}

    /* Enhanced Expander */
    .streamlit-expanderHeader {{
        background-color: var(--surface);
        border-radius: var(--radius-md);
        font-weight: {TYPOGRAPHY['font_weight_semibold']};
        transition: all var(--duration-normal) var(--ease-in-out);
        border: 1px solid transparent;
    }}

    .streamlit-expanderHeader:hover {{
        background: {colors['gradient_primary']};
        color: white;
        transform: translateX(4px);
        border-color: var(--primary);
    }}

    /* Enhanced Tabs */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 8px;
        background-color: var(--surface);
        padding: 8px;
        border-radius: var(--radius-lg);
        box-shadow: var(--shadow-sm);
    }}

    .stTabs [data-baseweb="tab"] {{
        border-radius: var(--radius-md);
        padding: 12px 24px;
        font-weight: {TYPOGRAPHY['font_weight_semibold']};
        transition: all var(--duration-normal) var(--ease-in-out);
        border: 2px solid transparent;
    }}

    .stTabs [data-baseweb="tab"]:hover {{
        background-color: var(--background);
        transform: translateY(-2px);
    }}

    .stTabs [aria-selected="true"] {{
        background: {colors['gradient_primary']} !important;
        color: white !important;
        box-shadow: var(--shadow-md);
    }}

    /* Dataframe */
    .dataframe {{
        border-radius: var(--radius-md);
        overflow: hidden;
        box-shadow: var(--shadow-sm);
    }}

    /* Input Fields with Floating Labels */
    .stTextInput > div > div > input,
    .stSelectbox > div > div > select,
    .stMultiSelect > div > div {{
        border-radius: var(--radius-md);
        border: 2px solid var(--primary);
        padding: var(--space-md);
        font-size: 1rem;
        transition: all var(--duration-normal) var(--ease-in-out);
    }}

    .stTextInput > div > div > input:focus,
    .stSelectbox > div > div > select:focus {{
        border-color: var(--accent);
        box-shadow: 0 0 0 3px rgba(241, 143, 1, 0.1);
        transform: translateY(-2px);
    }}

    /* Floating Label Effect */
    .stTextInput > label,
    .stSelectbox > label,
    .stMultiSelect > label {{
        font-weight: {TYPOGRAPHY['font_weight_semibold']};
        color: var(--text);
        transition: all var(--duration-normal) var(--ease-in-out);
    }}

    .stTextInput > div > div > input:focus ~ label,
    .stTextInput > div > div > input:not(:placeholder-shown) ~ label {{
        color: var(--accent);
        transform: translateY(-4px);
        font-size: 0.875rem;
    }}

    /* Slider */
    .stSlider > div > div > div > div {{
        background-color: var(--primary);
    }}

    /* Enhanced File Uploader with Drag-Drop Feedback */
    [data-testid="stFileUploader"] {{
        border: 2px dashed var(--primary);
        border-radius: var(--radius-lg);
        padding: var(--space-2xl);
        background-color: var(--surface);
        transition: all var(--duration-normal) var(--ease-in-out);
        position: relative;
        overflow: hidden;
    }}

    [data-testid="stFileUploader"]::before {{
        content: "";
        position: absolute;
        inset: 0;
        background: {colors['gradient_primary']};
        opacity: 0;
        transition: opacity var(--duration-normal) var(--ease-in-out);
    }}

    [data-testid="stFileUploader"]:hover {{
        border-color: var(--accent);
        background-color: rgba(241, 143, 1, 0.05);
        transform: scale(1.02);
        box-shadow: var(--shadow-lg);
    }}

    [data-testid="stFileUploader"]:hover::before {{
        opacity: 0.05;
    }}

    /* Drag Over State */
    [data-testid="stFileUploader"].drag-over {{
        border-color: var(--success);
        background-color: rgba(6, 214, 160, 0.1);
        transform: scale(1.05);
    }}

    /* Success/Warning/Error Messages */
    .stSuccess {{
        background-color: var(--success);
        color: white;
        border-radius: var(--radius-md);
        padding: var(--space-lg);
    }}

    .stWarning {{
        background-color: var(--warning);
        color: var(--text);
        border-radius: var(--radius-md);
        padding: var(--space-lg);
    }}

    .stError {{
        background-color: var(--error);
        color: white;
        border-radius: var(--radius-md);
        padding: var(--space-lg);
    }}

    /* Enhanced Focus States for Accessibility */
    *:focus {{
        outline: 2px solid var(--accent);
        outline-offset: 2px;
        transition: outline-offset var(--duration-fast) var(--ease-out);
    }}

    *:focus:not(:focus-visible) {{
        outline: none;
    }}

    *:focus-visible {{
        outline: 3px solid var(--accent);
        outline-offset: 3px;
        box-shadow: 0 0 0 4px rgba(241, 143, 1, 0.2);
    }}

    /* Loading Animations */
    @keyframes pulse {{
        0%, 100% {{ opacity: 1; }}
        50% {{ opacity: 0.5; }}
    }}

    @keyframes spin {{
        0% {{ transform: rotate(0deg); }}
        100% {{ transform: rotate(360deg); }}
    }}

    @keyframes bounce {{
        0%, 100% {{ transform: translateY(0); }}
        50% {{ transform: translateY(-10px); }}
    }}

    @keyframes fade-in {{
        from {{ opacity: 0; }}
        to {{ opacity: 1; }}
    }}

    @keyframes slide-in-right {{
        from {{
            transform: translateX(100%);
            opacity: 0;
        }}
        to {{
            transform: translateX(0);
            opacity: 1;
        }}
    }}

    @keyframes slide-in-left {{
        from {{
            transform: translateX(-100%);
            opacity: 0;
        }}
        to {{
            transform: translateX(0);
            opacity: 1;
        }}
    }}

    .stSpinner > div {{
        border-color: var(--primary) !important;
        animation: spin 1s linear infinite;
    }}

    /* Skeleton Loading */
    .skeleton {{
        background: linear-gradient(
            90deg,
            var(--surface) 0%,
            var(--background) 50%,
            var(--surface) 100%
        );
        background-size: 200% 100%;
        animation: loading 1.5s ease-in-out infinite;
    }}

    @keyframes loading {{
        0% {{ background-position: 200% 0; }}
        100% {{ background-position: -200% 0; }}
    }}

    /* Advanced Glassmorphism Effect */
    .glass {{
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px) saturate(180%);
        -webkit-backdrop-filter: blur(10px) saturate(180%);
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: var(--radius-lg);
        box-shadow: var(--shadow-lg);
        transition: all var(--duration-normal) var(--ease-in-out);
    }}

    .glass:hover {{
        background: rgba(255, 255, 255, 0.15);
        border-color: rgba(255, 255, 255, 0.3);
        transform: translateY(-2px);
    }}

    /* Advanced Neumorphism Effect */
    .neumorphism {{
        background: var(--surface);
        box-shadow: 8px 8px 16px rgba(0, 0, 0, 0.1),
                    -8px -8px 16px rgba(255, 255, 255, 0.1);
        border-radius: var(--radius-lg);
        transition: all var(--duration-normal) var(--ease-in-out);
    }}

    .neumorphism:hover {{
        box-shadow: 12px 12px 24px rgba(0, 0, 0, 0.15),
                    -12px -12px 24px rgba(255, 255, 255, 0.15);
    }}

    .neumorphism:active {{
        box-shadow: inset 4px 4px 8px rgba(0, 0, 0, 0.1),
                    inset -4px -4px 8px rgba(255, 255, 255, 0.1);
    }}

    /* Advanced Hover Effects */
    .hover-lift {{
        transition: transform var(--duration-normal) var(--ease-out),
                    box-shadow var(--duration-normal) var(--ease-out);
    }}

    .hover-lift:hover {{
        transform: translateY(-4px);
        box-shadow: var(--shadow-xl);
    }}

    .hover-scale {{
        transition: transform var(--duration-normal) var(--ease-out);
    }}

    .hover-scale:hover {{
        transform: scale(1.05);
    }}

    .hover-glow {{
        transition: box-shadow var(--duration-normal) var(--ease-out);
    }}

    .hover-glow:hover {{
        box-shadow: 0 0 20px var(--primary), var(--shadow-lg);
    }}

    .hover-rotate {{
        transition: transform var(--duration-normal) var(--ease-out);
    }}

    .hover-rotate:hover {{
        transform: rotate(2deg);
    }}

    /* Ripple Effect */
    @keyframes ripple {{
        0% {{
            transform: scale(0);
            opacity: 1;
        }}
        100% {{
            transform: scale(4);
            opacity: 0;
        }}
    }}

    .ripple {{
        position: relative;
        overflow: hidden;
    }}

    .ripple::after {{
        content: "";
        position: absolute;
        top: 50%;
        left: 50%;
        width: 0;
        height: 0;
        border-radius: 50%;
        background: rgba(255, 255, 255, 0.5);
        transform: translate(-50%, -50%);
        animation: ripple 0.6s ease-out;
    }}

    /* Hide Streamlit Branding */
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    header {{visibility: hidden;}}
    </style>
    """

    return css


def load_theme(theme="light"):
    """
    Load and apply theme to Streamlit app.

    Args:
        theme: Theme name ('light' or 'dark')
    """
    import streamlit as st

    css = get_css(theme)
    st.markdown(css, unsafe_allow_html=True)


def create_metric_card(title, value, delta=None, icon="📊"):
    """
    Create a styled metric card.

    Args:
        title: Card title
        value: Metric value
        delta: Optional delta value
        icon: Optional icon emoji

    Returns:
        str: HTML for metric card
    """
    delta_html = ""
    if delta is not None:
        delta_color = "var(--success)" if delta >= 0 else "var(--error)"
        delta_symbol = "▲" if delta >= 0 else "▼"
        delta_html = f"""
        <div style="color: {delta_color}; font-size: 0.9rem; margin-top: 8px;">
            {delta_symbol} {abs(delta)}%
        </div>
        """

    html = f"""
    <div style="
        background: var(--surface);
        border-radius: var(--radius-lg);
        padding: var(--space-xl);
        box-shadow: var(--shadow-md);
        transition: transform var(--duration-normal) var(--ease-out);
    " class="hover-lift">
        <div style="display: flex; align-items: center; gap: 12px;">
            <span style="font-size: 2rem;">{icon}</span>
            <div>
                <div style="color: var(--text-secondary); font-size: 0.875rem; font-weight: 500;">
                    {title}
                </div>
                <div style="color: var(--primary); font-size: 2rem; font-weight: 700; margin-top: 4px;">
                    {value}
                </div>
                {delta_html}
            </div>
        </div>
    </div>
    """
    return html



def create_info_card(title, description, action_text=None, action_url=None, icon="ℹ️"):
    """
    Create an info card with title, description, and optional action.

    Args:
        title: Card title
        description: Card description
        action_text: Optional action button text
        action_url: Optional action URL
        icon: Optional icon emoji

    Returns:
        str: HTML for info card
    """
    action_html = ""
    if action_text and action_url:
        action_html = f"""
        <a href="{action_url}" style="
            display: inline-block;
            margin-top: 16px;
            padding: 8px 16px;
            background: var(--primary);
            color: white;
            text-decoration: none;
            border-radius: var(--radius-md);
            font-weight: 600;
            transition: all var(--duration-normal) var(--ease-out);
        " onmouseover="this.style.transform='translateY(-2px)'; this.style.boxShadow='var(--shadow-lg)'"
           onmouseout="this.style.transform='translateY(0)'; this.style.boxShadow='var(--shadow-md)'">
            {action_text} →
        </a>
        """

    html = f"""
    <div style="
        background: var(--surface);
        border-radius: var(--radius-lg);
        padding: var(--space-xl);
        box-shadow: var(--shadow-md);
        border-left: 4px solid var(--primary);
    ">
        <div style="display: flex; gap: 16px;">
            <span style="font-size: 2rem;">{icon}</span>
            <div style="flex: 1;">
                <h3 style="margin: 0 0 8px 0; color: var(--text); font-size: 1.25rem;">
                    {title}
                </h3>
                <p style="margin: 0; color: var(--text-secondary); line-height: 1.6;">
                    {description}
                </p>
                {action_html}
            </div>
        </div>
    </div>
    """
    return html


def create_alert(message, alert_type="info", dismissible=False):
    """
    Create an alert/notification component.

    Args:
        message: Alert message
        alert_type: Type of alert ('success', 'warning', 'error', 'info')
        dismissible: Whether alert can be dismissed

    Returns:
        str: HTML for alert
    """
    colors = {
        "success": {"bg": "var(--success)", "icon": "✓"},
        "warning": {"bg": "var(--warning)", "icon": "⚠"},
        "error": {"bg": "var(--error)", "icon": "✕"},
        "info": {"bg": "var(--primary)", "icon": "ℹ"},
    }

    color_config = colors.get(alert_type, colors["info"])
    dismiss_btn = ""
    if dismissible:
        dismiss_btn = """
        <button onclick="this.parentElement.style.display='none'" style="
            background: none;
            border: none;
            color: white;
            font-size: 1.5rem;
            cursor: pointer;
            padding: 0;
            margin-left: auto;
        ">×</button>
        """

    html = f"""
    <div style="
        background: {color_config['bg']};
        color: white;
        border-radius: var(--radius-md);
        padding: var(--space-lg);
        display: flex;
        align-items: center;
        gap: 12px;
        box-shadow: var(--shadow-md);
        margin: 16px 0;
    ">
        <span style="font-size: 1.5rem; font-weight: bold;">{color_config['icon']}</span>
        <span style="flex: 1;">{message}</span>
        {dismiss_btn}
    </div>
    """
    return html


def create_badge(text, badge_type="primary"):
    """
    Create a badge component.

    Args:
        text: Badge text
        badge_type: Type of badge ('primary', 'success', 'warning', 'error', 'secondary')

    Returns:
        str: HTML for badge
    """
    colors = {
        "primary": "var(--primary)",
        "success": "var(--success)",
        "warning": "var(--warning)",
        "error": "var(--error)",
        "secondary": "var(--secondary)",
    }

    bg_color = colors.get(badge_type, colors["primary"])

    html = f"""
    <span style="
        display: inline-block;
        background: {bg_color};
        color: white;
        padding: 4px 12px;
        border-radius: var(--radius-full);
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    ">
        {text}
    </span>
    """
    return html


def create_progress_bar(percentage, label="", show_percentage=True):
    """
    Create a progress bar component.

    Args:
        percentage: Progress percentage (0-100)
        label: Optional label
        show_percentage: Whether to show percentage text

    Returns:
        str: HTML for progress bar
    """
    percentage = max(0, min(100, percentage))  # Clamp between 0-100

    percentage_text = ""
    if show_percentage:
        percentage_text = f"""
        <span style="
            font-size: 0.875rem;
            font-weight: 600;
            color: var(--text);
        ">{percentage}%</span>
        """

    label_html = ""
    if label:
        label_html = f"""
        <div style="
            display: flex;
            justify-content: space-between;
            margin-bottom: 8px;
        ">
            <span style="font-size: 0.875rem; color: var(--text-secondary);">
                {label}
            </span>
            {percentage_text}
        </div>
        """

    html = f"""
    <div style="margin: 16px 0;">
        {label_html}
        <div style="
            background: var(--background);
            border-radius: var(--radius-full);
            height: 8px;
            overflow: hidden;
        ">
            <div style="
                background: linear-gradient(90deg, var(--primary), var(--accent));
                height: 100%;
                width: {percentage}%;
                border-radius: var(--radius-full);
                transition: width var(--duration-slow) var(--ease-out);
            "></div>
        </div>
    </div>
    """
    return html


def create_chip(text, removable=False, chip_id=""):
    """
    Create a chip/tag component.

    Args:
        text: Chip text
        removable: Whether chip can be removed
        chip_id: Unique ID for chip (required if removable)

    Returns:
        str: HTML for chip
    """
    remove_btn = ""
    if removable and chip_id:
        remove_btn = f"""
        <button onclick="document.getElementById('{chip_id}').style.display='none'" style="
            background: none;
            border: none;
            color: var(--text);
            font-size: 1rem;
            cursor: pointer;
            padding: 0;
            margin-left: 8px;
            opacity: 0.7;
        ">×</button>
        """

    html = f"""
    <span id="{chip_id}" style="
        display: inline-flex;
        align-items: center;
        background: var(--surface);
        border: 1px solid var(--primary);
        color: var(--text);
        padding: 6px 12px;
        border-radius: var(--radius-full);
        font-size: 0.875rem;
        margin: 4px;
        box-shadow: var(--shadow-sm);
    ">
        {text}
        {remove_btn}
    </span>
    """
    return html


def create_skeleton_loader(width="100%", height="20px", count=1):
    """
    Create skeleton loading placeholder.

    Args:
        width: Width of skeleton
        height: Height of skeleton
        count: Number of skeleton lines

    Returns:
        str: HTML for skeleton loader
    """
    skeletons = ""
    for i in range(count):
        skeletons += f"""
        <div style="
            width: {width};
            height: {height};
            background: linear-gradient(
                90deg,
                var(--surface) 0%,
                var(--background) 50%,
                var(--surface) 100%
            );
            background-size: 200% 100%;
            animation: loading 1.5s ease-in-out infinite;
            border-radius: var(--radius-md);
            margin: 8px 0;
        "></div>
        """

    html = f"""
    <div>
        {skeletons}
    </div>
    """
    return html


def create_empty_state(title, description, icon="📭", action_text=None):
    """
    Create an empty state component.

    Args:
        title: Empty state title
        description: Empty state description
        icon: Icon emoji
        action_text: Optional action button text

    Returns:
        str: HTML for empty state
    """
    action_html = ""
    if action_text:
        action_html = f"""
        <button style="
            margin-top: 24px;
            padding: 12px 24px;
            background: var(--primary);
            color: white;
            border: none;
            border-radius: var(--radius-md);
            font-weight: 600;
            cursor: pointer;
            box-shadow: var(--shadow-md);
            transition: all var(--duration-normal) var(--ease-out);
        " onmouseover="this.style.transform='translateY(-2px)'"
           onmouseout="this.style.transform='translateY(0)'">
            {action_text}
        </button>
        """

    html = f"""
    <div style="
        text-align: center;
        padding: var(--space-4xl);
        background: var(--surface);
        border-radius: var(--radius-lg);
        box-shadow: var(--shadow-sm);
    ">
        <div style="font-size: 4rem; margin-bottom: 16px; opacity: 0.5;">
            {icon}
        </div>
        <h3 style="
            margin: 0 0 8px 0;
            color: var(--text);
            font-size: 1.5rem;
        ">
            {title}
        </h3>
        <p style="
            margin: 0;
            color: var(--text-secondary);
            font-size: 1rem;
            max-width: 400px;
            margin: 0 auto;
        ">
            {description}
        </p>
        {action_html}
    </div>
    """
    return html


def create_tooltip(text, tooltip_text, position="top"):
    """
    Create a tooltip component.

    Args:
        text: Text to show
        tooltip_text: Tooltip content
        position: Tooltip position ('top', 'bottom', 'left', 'right')

    Returns:
        str: HTML for tooltip
    """
    position_styles = {
        "top": "bottom: 100%; left: 50%; transform: translateX(-50%); margin-bottom: 8px;",
        "bottom": "top: 100%; left: 50%; transform: translateX(-50%); margin-top: 8px;",
        "left": "right: 100%; top: 50%; transform: translateY(-50%); margin-right: 8px;",
        "right": "left: 100%; top: 50%; transform: translateY(-50%); margin-left: 8px;",
    }

    position_style = position_styles.get(position, position_styles["top"])

    html = f"""
    <span style="
        position: relative;
        display: inline-block;
        cursor: help;
        border-bottom: 1px dashed var(--text-secondary);
    " onmouseenter="this.querySelector('.tooltip-content').style.opacity='1'; this.querySelector('.tooltip-content').style.visibility='visible'"
       onmouseleave="this.querySelector('.tooltip-content').style.opacity='0'; this.querySelector('.tooltip-content').style.visibility='hidden'">
        {text}
        <span class="tooltip-content" style="
            position: absolute;
            {position_style}
            background: var(--text);
            color: var(--surface);
            padding: 8px 12px;
            border-radius: var(--radius-md);
            font-size: 0.875rem;
            white-space: nowrap;
            opacity: 0;
            visibility: hidden;
            transition: all var(--duration-normal) var(--ease-out);
            z-index: 1000;
            box-shadow: var(--shadow-lg);
        ">
            {tooltip_text}
        </span>
    </span>
    """
    return html


def create_breadcrumb(items):
    """
    Create a breadcrumb navigation component.

    Args:
        items: List of tuples (text, url) or just text for current page

    Returns:
        str: HTML for breadcrumb
    """
    breadcrumb_items = []
    for i, item in enumerate(items):
        if isinstance(item, tuple):
            text, url = item
            breadcrumb_items.append(
                f'<a href="{url}" style="color: var(--primary); text-decoration: none;">{text}</a>'
            )
        else:
            breadcrumb_items.append(f'<span style="color: var(--text);">{item}</span>')

        if i < len(items) - 1:
            breadcrumb_items.append(
                '<span style="color: var(--text-secondary); margin: 0 8px;">/</span>'
            )

    html = f"""
    <nav style="
        padding: var(--space-md);
        background: var(--surface);
        border-radius: var(--radius-md);
        font-size: 0.875rem;
        margin-bottom: 16px;
    ">
        {"".join(breadcrumb_items)}
    </nav>
    """
    return html


def create_stat_card(title, value, change=None, icon="📊", trend="up"):
    """
    Create a statistics card with trend indicator.

    Args:
        title: Stat title
        value: Stat value
        change: Optional change value (e.g., "+12.5%")
        icon: Icon emoji
        trend: Trend direction ('up', 'down', 'neutral')

    Returns:
        str: HTML for stat card
    """
    trend_colors = {"up": "var(--success)", "down": "var(--error)", "neutral": "var(--text-secondary)"}

    trend_icons = {"up": "↗", "down": "↘", "neutral": "→"}

    change_html = ""
    if change:
        trend_color = trend_colors.get(trend, trend_colors["neutral"])
        trend_icon = trend_icons.get(trend, trend_icons["neutral"])
        change_html = f"""
        <div style="
            display: flex;
            align-items: center;
            gap: 4px;
            margin-top: 8px;
            color: {trend_color};
            font-size: 0.875rem;
            font-weight: 600;
        ">
            <span>{trend_icon}</span>
            <span>{change}</span>
        </div>
        """

    html = f"""
    <div style="
        background: var(--surface);
        border-radius: var(--radius-lg);
        padding: var(--space-xl);
        box-shadow: var(--shadow-md);
        transition: transform var(--duration-normal) var(--ease-out);
        border: 1px solid rgba(0,0,0,0.05);
    " onmouseover="this.style.transform='translateY(-4px)'; this.style.boxShadow='var(--shadow-lg)'"
       onmouseout="this.style.transform='translateY(0)'; this.style.boxShadow='var(--shadow-md)'">
        <div style="display: flex; justify-content: space-between; align-items: start;">
            <div>
                <div style="
                    color: var(--text-secondary);
                    font-size: 0.875rem;
                    font-weight: 500;
                    margin-bottom: 8px;
                ">
                    {title}
                </div>
                <div style="
                    color: var(--text);
                    font-size: 2rem;
                    font-weight: 700;
                ">
                    {value}
                </div>
                {change_html}
            </div>
            <div style="
                font-size: 2.5rem;
                opacity: 0.8;
            ">
                {icon}
            </div>
        </div>
    </div>
    """
    return html



def create_tab_navigation(tabs, current_tab, tab_key="main_tabs"):
    """
    Create a tab navigation component.

    Args:
        tabs: List of tuples (tab_name, icon_emoji)
        current_tab: Currently active tab name
        tab_key: Unique key for tab navigation

    Returns:
        str: HTML for tab navigation
    """
    tab_buttons = []
    for tab_name, icon in tabs:
        is_active = tab_name == current_tab
        active_style = ""
        if is_active:
            active_style = """
                background: var(--primary);
                color: white;
                box-shadow: var(--shadow-md);
            """
        else:
            active_style = """
                background: var(--surface);
                color: var(--text);
            """

        tab_buttons.append(
            f"""
            <button
                onclick="window.parent.postMessage({{type: 'streamlit:setComponentValue', value: '{tab_name}'}}, '*')"
                style="
                    {active_style}
                    border: none;
                    padding: 12px 24px;
                    border-radius: var(--radius-md);
                    font-weight: 600;
                    cursor: pointer;
                    transition: all var(--duration-normal) var(--ease-out);
                    display: flex;
                    align-items: center;
                    gap: 8px;
                    font-size: 1rem;
                "
                onmouseover="if('{is_active}' === 'False') this.style.background='var(--background)'"
                onmouseout="if('{is_active}' === 'False') this.style.background='var(--surface)'"
            >
                <span style="font-size: 1.2rem;">{icon}</span>
                <span>{tab_name}</span>
            </button>
            """
        )

    html = f"""
    <div style="
        display: flex;
        gap: 8px;
        padding: 16px;
        background: var(--surface);
        border-radius: var(--radius-lg);
        box-shadow: var(--shadow-md);
        margin-bottom: 24px;
        overflow-x: auto;
        flex-wrap: wrap;
    ">
        {"".join(tab_buttons)}
    </div>
    """
    return html


def create_theme_switcher(current_theme="light"):
    """
    Create an animated theme switcher toggle component.

    Args:
        current_theme: Current theme ('light' or 'dark')

    Returns:
        str: HTML for theme switcher
    """
    is_dark = current_theme == "dark"
    toggle_position = "translateX(28px)" if is_dark else "translateX(2px)"
    bg_color = "#4EA8DE" if is_dark else "#FFB703"
    
    html = f"""
    <div style="
        display: inline-flex;
        align-items: center;
        gap: 12px;
        padding: 8px 16px;
        background: var(--surface);
        border-radius: var(--radius-full);
        box-shadow: var(--shadow-md);
        transition: all var(--duration-normal) var(--ease-in-out);
    " class="theme-switcher-container">
        <span style="font-size: 1.2rem; opacity: {'1' if not is_dark else '0.5'}; transition: opacity var(--duration-normal);">
            ☀️
        </span>
        
        <div style="
            position: relative;
            width: 56px;
            height: 28px;
            background: {bg_color};
            border-radius: var(--radius-full);
            cursor: pointer;
            transition: background-color var(--duration-normal) var(--ease-in-out);
            box-shadow: inset 0 2px 4px rgba(0, 0, 0, 0.1);
        " class="theme-toggle-track">
            <div style="
                position: absolute;
                top: 2px;
                left: 0;
                width: 24px;
                height: 24px;
                background: white;
                border-radius: 50%;
                transform: {toggle_position};
                transition: transform var(--duration-normal) var(--ease-in-out);
                box-shadow: var(--shadow-md);
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 0.8rem;
            " class="theme-toggle-thumb">
                {'🌙' if is_dark else '☀️'}
            </div>
        </div>
        
        <span style="font-size: 1.2rem; opacity: {'1' if is_dark else '0.5'}; transition: opacity var(--duration-normal);">
            🌙
        </span>
    </div>
    
    <style>
    .theme-switcher-container:hover {{
        transform: scale(1.05);
        box-shadow: var(--shadow-lg);
    }}
    
    .theme-toggle-track:hover .theme-toggle-thumb {{
        transform: {toggle_position} scale(1.1);
    }}
    
    @keyframes theme-switch {{
        0% {{ transform: rotate(0deg); }}
        50% {{ transform: rotate(180deg); }}
        100% {{ transform: rotate(360deg); }}
    }}
    
    .theme-switching .theme-toggle-thumb {{
        animation: theme-switch 0.6s ease-in-out;
    }}
    </style>
    """
    return html


def create_theme_preview_card(theme_name="light"):
    """
    Create a theme preview card showing colors.

    Args:
        theme_name: Theme to preview ('light' or 'dark')

    Returns:
        str: HTML for theme preview
    """
    colors = THEMES[theme_name]
    
    html = f"""
    <div style="
        background: {colors['background']};
        border-radius: var(--radius-lg);
        padding: var(--space-lg);
        box-shadow: var(--shadow-md);
        border: 2px solid {colors['primary']};
        transition: all var(--duration-normal) var(--ease-in-out);
    ">
        <div style="
            color: {colors['text']};
            font-weight: 600;
            margin-bottom: 12px;
            text-transform: capitalize;
        ">
            {theme_name} Theme
        </div>
        
        <div style="display: flex; gap: 8px; flex-wrap: wrap;">
            <div style="
                width: 40px;
                height: 40px;
                background: {colors['primary']};
                border-radius: var(--radius-md);
                box-shadow: var(--shadow-sm);
            " title="Primary"></div>
            
            <div style="
                width: 40px;
                height: 40px;
                background: {colors['secondary']};
                border-radius: var(--radius-md);
                box-shadow: var(--shadow-sm);
            " title="Secondary"></div>
            
            <div style="
                width: 40px;
                height: 40px;
                background: {colors['accent']};
                border-radius: var(--radius-md);
                box-shadow: var(--shadow-sm);
            " title="Accent"></div>
            
            <div style="
                width: 40px;
                height: 40px;
                background: {colors['success']};
                border-radius: var(--radius-md);
                box-shadow: var(--shadow-sm);
            " title="Success"></div>
            
            <div style="
                width: 40px;
                height: 40px;
                background: {colors['warning']};
                border-radius: var(--radius-md);
                box-shadow: var(--shadow-sm);
            " title="Warning"></div>
            
            <div style="
                width: 40px;
                height: 40px;
                background: {colors['error']};
                border-radius: var(--radius-md);
                box-shadow: var(--shadow-sm);
            " title="Error"></div>
        </div>
        
        <div style="
            margin-top: 12px;
            padding: 12px;
            background: {colors['surface']};
            border-radius: var(--radius-md);
            color: {colors['text']};
            font-size: 0.875rem;
        ">
            Sample card with {theme_name} theme colors
        </div>
    </div>
    """
    return html


def get_system_theme_detection_script():
    """
    Generate JavaScript for system theme detection.

    Returns:
        str: JavaScript code for theme detection
    """
    script = """
    <script>
    // Detect system theme preference
    function detectSystemTheme() {
        if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) {
            return 'dark';
        }
        return 'light';
    }
    
    // Listen for system theme changes
    if (window.matchMedia) {
        window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', e => {
            const newTheme = e.matches ? 'dark' : 'light';
            console.log('System theme changed to:', newTheme);
            // Notify Streamlit about theme change
            window.parent.postMessage({
                type: 'streamlit:setComponentValue',
                value: newTheme
            }, '*');
        });
    }
    
    // Store theme in localStorage
    function saveTheme(theme) {
        localStorage.setItem('dashboard_theme', theme);
        // Sync across tabs
        localStorage.setItem('dashboard_theme_timestamp', Date.now());
    }
    
    // Load theme from localStorage
    function loadTheme() {
        return localStorage.getItem('dashboard_theme') || detectSystemTheme();
    }
    
    // Listen for storage events (cross-tab sync)
    window.addEventListener('storage', (e) => {
        if (e.key === 'dashboard_theme') {
            console.log('Theme synced from another tab:', e.newValue);
            window.parent.postMessage({
                type: 'streamlit:setComponentValue',
                value: e.newValue
            }, '*');
        }
    });
    
    // Initialize theme on load
    document.addEventListener('DOMContentLoaded', () => {
        const savedTheme = loadTheme();
        console.log('Loaded theme:', savedTheme);
    });
    </script>
    """
    return script


def apply_theme_transition_animation():
    """
    Generate CSS for smooth theme transition animation.

    Returns:
        str: CSS for theme transitions
    """
    css = """
    <style>
    /* Theme Transition Animation */
    @keyframes theme-fade-in {
        from {
            opacity: 0;
            transform: scale(0.95);
        }
        to {
            opacity: 1;
            transform: scale(1);
        }
    }
    
    .theme-transitioning {
        animation: theme-fade-in 0.3s ease-out;
    }
    
    /* Smooth color transitions for all elements */
    * {
        transition: background-color 0.3s ease-in-out,
                    color 0.3s ease-in-out,
                    border-color 0.3s ease-in-out,
                    box-shadow 0.3s ease-in-out !important;
    }
    
    /* Prevent transition on page load */
    .no-transition * {
        transition: none !important;
    }
    </style>
    """
    return css


def create_accordion(title, content, is_open=False, accordion_id="accordion"):
    """
    Create a collapsible accordion component.

    Args:
        title: Accordion title
        content: Accordion content (HTML string)
        is_open: Whether accordion starts open
        accordion_id: Unique ID for accordion

    Returns:
        str: HTML for accordion
    """
    display_style = "block" if is_open else "none"
    icon = "▼" if is_open else "▶"
    
    html = f"""
    <div style="
        background: var(--surface);
        border-radius: var(--radius-lg);
        box-shadow: var(--shadow-sm);
        margin: 12px 0;
        overflow: hidden;
        transition: all var(--duration-normal) var(--ease-in-out);
    " class="accordion-container">
        <div 
            onclick="
                var content = document.getElementById('{accordion_id}_content');
                var icon = document.getElementById('{accordion_id}_icon');
                if (content.style.display === 'none') {{
                    content.style.display = 'block';
                    icon.textContent = '▼';
                    this.style.background = 'var(--primary)';
                    this.style.color = 'white';
                }} else {{
                    content.style.display = 'none';
                    icon.textContent = '▶';
                    this.style.background = 'var(--surface)';
                    this.style.color = 'var(--text)';
                }}
            "
            style="
                padding: var(--space-lg);
                cursor: pointer;
                display: flex;
                justify-content: space-between;
                align-items: center;
                font-weight: 600;
                font-size: 1.1rem;
                color: var(--text);
                transition: all var(--duration-normal) var(--ease-in-out);
                background: {'var(--primary)' if is_open else 'var(--surface)'};
                color: {'white' if is_open else 'var(--text)'};
            "
            onmouseover="if(this.style.background !== 'var(--primary)') this.style.background='var(--background)'"
            onmouseout="if(this.style.background !== 'var(--primary)') this.style.background='var(--surface)'"
        >
            <span>{title}</span>
            <span id="{accordion_id}_icon" style="
                font-size: 0.8rem;
                transition: transform var(--duration-normal) var(--ease-in-out);
            ">{icon}</span>
        </div>
        
        <div id="{accordion_id}_content" style="
            display: {display_style};
            padding: var(--space-lg);
            border-top: 1px solid var(--background);
            animation: accordion-slide-down 0.3s ease-out;
        ">
            {content}
        </div>
    </div>
    
    <style>
    @keyframes accordion-slide-down {{
        from {{
            opacity: 0;
            transform: translateY(-10px);
        }}
        to {{
            opacity: 1;
            transform: translateY(0);
        }}
    }}
    </style>
    """
    return html


def create_modal(title, content, modal_id="modal", show_close=True):
    """
    Create a modal/dialog component with backdrop.

    Args:
        title: Modal title
        content: Modal content (HTML string)
        modal_id: Unique ID for modal
        show_close: Whether to show close button

    Returns:
        str: HTML for modal
    """
    close_btn = ""
    if show_close:
        close_btn = f"""
        <button 
            onclick="document.getElementById('{modal_id}').style.display='none'"
            style="
                position: absolute;
                top: 16px;
                right: 16px;
                background: none;
                border: none;
                font-size: 1.5rem;
                cursor: pointer;
                color: var(--text-secondary);
                transition: color var(--duration-fast) var(--ease-out);
                padding: 4px 8px;
            "
            onmouseover="this.style.color='var(--error)'"
            onmouseout="this.style.color='var(--text-secondary)'"
        >×</button>
        """
    
    html = f"""
    <div id="{modal_id}" style="
        display: none;
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: rgba(0, 0, 0, 0.5);
        backdrop-filter: blur(4px);
        z-index: 9999;
        animation: modal-fade-in 0.3s ease-out;
    " onclick="if(event.target.id === '{modal_id}') this.style.display='none'">
        <div style="
            position: relative;
            background: var(--surface);
            border-radius: var(--radius-lg);
            box-shadow: var(--shadow-xl);
            max-width: 600px;
            width: 90%;
            margin: 5% auto;
            padding: var(--space-2xl);
            animation: modal-slide-up 0.3s ease-out;
        " onclick="event.stopPropagation()">
            {close_btn}
            
            <h2 style="
                margin: 0 0 16px 0;
                color: var(--text);
                font-size: 1.5rem;
            ">{title}</h2>
            
            <div style="
                color: var(--text);
                line-height: 1.6;
            ">
                {content}
            </div>
        </div>
    </div>
    
    <style>
    @keyframes modal-fade-in {{
        from {{ opacity: 0; }}
        to {{ opacity: 1; }}
    }}
    
    @keyframes modal-slide-up {{
        from {{
            opacity: 0;
            transform: translateY(50px);
        }}
        to {{
            opacity: 1;
            transform: translateY(0);
        }}
    }}
    </style>
    """
    return html


def create_pagination(current_page, total_pages, pagination_id="pagination"):
    """
    Create a pagination component.

    Args:
        current_page: Current page number (1-indexed)
        total_pages: Total number of pages
        pagination_id: Unique ID for pagination

    Returns:
        str: HTML for pagination
    """
    # Calculate page range to show
    max_visible = 7
    start_page = max(1, current_page - 3)
    end_page = min(total_pages, start_page + max_visible - 1)
    
    if end_page - start_page < max_visible - 1:
        start_page = max(1, end_page - max_visible + 1)
    
    # Build page buttons
    page_buttons = []
    
    # Previous button
    prev_disabled = current_page == 1
    prev_style = "opacity: 0.5; cursor: not-allowed;" if prev_disabled else "cursor: pointer;"
    page_buttons.append(f"""
        <button 
            onclick="if({current_page} > 1) window.parent.postMessage({{type: 'streamlit:setComponentValue', value: {current_page - 1}}}, '*')"
            style="
                padding: 8px 12px;
                background: var(--surface);
                border: 1px solid var(--primary);
                border-radius: var(--radius-md);
                color: var(--text);
                font-weight: 600;
                transition: all var(--duration-normal) var(--ease-out);
                {prev_style}
            "
            {'disabled' if prev_disabled else ''}
            onmouseover="if(!this.disabled) this.style.background='var(--primary)'; if(!this.disabled) this.style.color='white'"
            onmouseout="if(!this.disabled) this.style.background='var(--surface)'; if(!this.disabled) this.style.color='var(--text)'"
        >← Prev</button>
    """)
    
    # First page
    if start_page > 1:
        page_buttons.append(f"""
            <button 
                onclick="window.parent.postMessage({{type: 'streamlit:setComponentValue', value: 1}}, '*')"
                style="
                    padding: 8px 12px;
                    background: var(--surface);
                    border: 1px solid var(--primary);
                    border-radius: var(--radius-md);
                    color: var(--text);
                    font-weight: 600;
                    cursor: pointer;
                    transition: all var(--duration-normal) var(--ease-out);
                "
                onmouseover="this.style.background='var(--primary)'; this.style.color='white'"
                onmouseout="this.style.background='var(--surface)'; this.style.color='var(--text)'"
            >1</button>
        """)
        if start_page > 2:
            page_buttons.append('<span style="padding: 8px;">...</span>')
    
    # Page numbers
    for page in range(start_page, end_page + 1):
        is_current = page == current_page
        button_style = """
            background: var(--primary);
            color: white;
            box-shadow: var(--shadow-md);
        """ if is_current else """
            background: var(--surface);
            color: var(--text);
        """
        
        page_buttons.append(f"""
            <button 
                onclick="window.parent.postMessage({{type: 'streamlit:setComponentValue', value: {page}}}, '*')"
                style="
                    padding: 8px 12px;
                    {button_style}
                    border: 1px solid var(--primary);
                    border-radius: var(--radius-md);
                    font-weight: 600;
                    cursor: pointer;
                    transition: all var(--duration-normal) var(--ease-out);
                    min-width: 40px;
                "
                {'disabled' if is_current else ''}
                onmouseover="if(!this.disabled) this.style.background='var(--primary)'; if(!this.disabled) this.style.color='white'"
                onmouseout="if(!this.disabled) this.style.background='var(--surface)'; if(!this.disabled) this.style.color='var(--text)'"
            >{page}</button>
        """)
    
    # Last page
    if end_page < total_pages:
        if end_page < total_pages - 1:
            page_buttons.append('<span style="padding: 8px;">...</span>')
        page_buttons.append(f"""
            <button 
                onclick="window.parent.postMessage({{type: 'streamlit:setComponentValue', value: {total_pages}}}, '*')"
                style="
                    padding: 8px 12px;
                    background: var(--surface);
                    border: 1px solid var(--primary);
                    border-radius: var(--radius-md);
                    color: var(--text);
                    font-weight: 600;
                    cursor: pointer;
                    transition: all var(--duration-normal) var(--ease-out);
                "
                onmouseover="this.style.background='var(--primary)'; this.style.color='white'"
                onmouseout="this.style.background='var(--surface)'; this.style.color='var(--text)'"
            >{total_pages}</button>
        """)
    
    # Next button
    next_disabled = current_page == total_pages
    next_style = "opacity: 0.5; cursor: not-allowed;" if next_disabled else "cursor: pointer;"
    page_buttons.append(f"""
        <button 
            onclick="if({current_page} < {total_pages}) window.parent.postMessage({{type: 'streamlit:setComponentValue', value: {current_page + 1}}}, '*')"
            style="
                padding: 8px 12px;
                background: var(--surface);
                border: 1px solid var(--primary);
                border-radius: var(--radius-md);
                color: var(--text);
                font-weight: 600;
                transition: all var(--duration-normal) var(--ease-out);
                {next_style}
            "
            {'disabled' if next_disabled else ''}
            onmouseover="if(!this.disabled) this.style.background='var(--primary)'; if(!this.disabled) this.style.color='white'"
            onmouseout="if(!this.disabled) this.style.background='var(--surface)'; if(!this.disabled) this.style.color='var(--text)'"
        >Next →</button>
    """)
    
    html = f"""
    <div id="{pagination_id}" style="
        display: flex;
        gap: 8px;
        align-items: center;
        justify-content: center;
        padding: var(--space-lg);
        background: var(--surface);
        border-radius: var(--radius-lg);
        box-shadow: var(--shadow-sm);
        flex-wrap: wrap;
    ">
        {"".join(page_buttons)}
    </div>
    
    <div style="
        text-align: center;
        margin-top: 12px;
        color: var(--text-secondary);
        font-size: 0.875rem;
    ">
        Page {current_page} of {total_pages}
    </div>
    """
    return html


def create_metric_card_with_sparkline(title, value, sparkline_data=None, delta=None, icon="📊"):
    """
    Create a metric card with sparkline chart.

    Args:
        title: Card title
        value: Metric value
        sparkline_data: List of values for sparkline (e.g., [10, 15, 13, 17, 20])
        delta: Optional delta value
        icon: Optional icon emoji

    Returns:
        str: HTML for metric card with sparkline
    """
    delta_html = ""
    if delta is not None:
        delta_color = "var(--success)" if delta >= 0 else "var(--error)"
        delta_symbol = "▲" if delta >= 0 else "▼"
        delta_html = f"""
        <div style="color: {delta_color}; font-size: 0.9rem; margin-top: 8px;">
            {delta_symbol} {abs(delta)}%
        </div>
        """
    
    sparkline_html = ""
    if sparkline_data and len(sparkline_data) > 1:
        # Normalize data to 0-100 range for SVG
        min_val = min(sparkline_data)
        max_val = max(sparkline_data)
        range_val = max_val - min_val if max_val != min_val else 1
        
        normalized = [(val - min_val) / range_val * 40 for val in sparkline_data]
        
        # Create SVG path
        points = []
        width = 100
        step = width / (len(normalized) - 1) if len(normalized) > 1 else width
        
        for i, val in enumerate(normalized):
            x = i * step
            y = 50 - val  # Invert Y axis (SVG coordinates)
            points.append(f"{x},{y}")
        
        path_data = "M " + " L ".join(points)
        
        # Determine sparkline color based on trend
        sparkline_color = "var(--success)" if sparkline_data[-1] >= sparkline_data[0] else "var(--error)"
        
        sparkline_html = f"""
        <div style="margin-top: 12px;">
            <svg width="100%" height="50" viewBox="0 0 100 50" preserveAspectRatio="none">
                <path 
                    d="{path_data}" 
                    fill="none" 
                    stroke="{sparkline_color}" 
                    stroke-width="2"
                    vector-effect="non-scaling-stroke"
                />
                <path 
                    d="{path_data} L 100,50 L 0,50 Z" 
                    fill="{sparkline_color}" 
                    opacity="0.1"
                />
            </svg>
        </div>
        """
    
    html = f"""
    <div style="
        background: var(--surface);
        border-radius: var(--radius-lg);
        padding: var(--space-xl);
        box-shadow: var(--shadow-md);
        transition: transform var(--duration-normal) var(--ease-out);
    " class="hover-lift">
        <div style="display: flex; align-items: center; gap: 12px;">
            <span style="font-size: 2rem;">{icon}</span>
            <div style="flex: 1;">
                <div style="color: var(--text-secondary); font-size: 0.875rem; font-weight: 500;">
                    {title}
                </div>
                <div style="color: var(--primary); font-size: 2rem; font-weight: 700; margin-top: 4px;">
                    {value}
                </div>
                {delta_html}
            </div>
        </div>
        {sparkline_html}
    </div>
    """
    return html


def create_progress_stepper(steps, current_step, visited_steps=None):
    """
    Create a horizontal progress stepper for tab navigation.

    Args:
        steps: List of step names (e.g., ["Home", "Upload", "EDA", ...])
        current_step: Current active step name
        visited_steps: Set of visited step names

    Returns:
        str: HTML for progress stepper
    """
    if visited_steps is None:
        visited_steps = {current_step}
    
    total_steps = len(steps)
    current_index = steps.index(current_step) if current_step in steps else 0
    progress_percentage = ((current_index + 1) / total_steps) * 100
    
    step_items = []
    
    for i, step in enumerate(steps):
        is_current = step == current_step
        is_visited = step in visited_steps
        is_completed = i < current_index
        
        # Determine step state
        if is_completed:
            step_color = "var(--success)"
            step_icon = "✓"
            step_bg = "var(--success)"
        elif is_current:
            step_color = "var(--primary)"
            step_icon = str(i + 1)
            step_bg = "var(--primary)"
        elif is_visited:
            step_color = "var(--secondary)"
            step_icon = str(i + 1)
            step_bg = "var(--secondary)"
        else:
            step_color = "var(--text-secondary)"
            step_icon = str(i + 1)
            step_bg = "var(--background)"
        
        # Step circle
        step_circle = f"""
        <div style="
            width: 40px;
            height: 40px;
            border-radius: 50%;
            background: {step_bg};
            color: white;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            font-size: 1rem;
            box-shadow: {'var(--shadow-lg)' if is_current else 'var(--shadow-sm)'};
            transition: all var(--duration-normal) var(--ease-out);
            z-index: 2;
            position: relative;
            {'animation: pulse 2s infinite;' if is_current else ''}
        ">
            {step_icon}
        </div>
        """
        
        # Step label
        step_label = f"""
        <div style="
            margin-top: 8px;
            font-size: 0.75rem;
            font-weight: {'700' if is_current else '500'};
            color: {step_color};
            text-align: center;
            white-space: nowrap;
        ">
            {step}
        </div>
        """
        
        # Connector line (except for last step)
        connector = ""
        if i < total_steps - 1:
            connector_color = "var(--success)" if is_completed else "var(--background)"
            connector = f"""
            <div style="
                flex: 1;
                height: 3px;
                background: {connector_color};
                margin: 0 8px;
                align-self: center;
                transition: background var(--duration-normal) var(--ease-out);
                position: relative;
                top: -15px;
            "></div>
            """
        
        step_items.append(f"""
        <div style="
            display: flex;
            flex-direction: column;
            align-items: center;
            position: relative;
        ">
            {step_circle}
            {step_label}
        </div>
        {connector}
        """)
    
    html = f"""
    <div style="
        background: var(--surface);
        border-radius: var(--radius-lg);
        padding: var(--space-xl);
        box-shadow: var(--shadow-md);
        margin-bottom: 24px;
    ">
        <div style="
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 16px;
        ">
            <div style="
                font-weight: 600;
                color: var(--text);
                font-size: 1rem;
            ">
                Progress: Step {current_index + 1} of {total_steps}
            </div>
            <div style="
                font-weight: 700;
                color: var(--primary);
                font-size: 1.1rem;
            ">
                {progress_percentage:.0f}%
            </div>
        </div>
        
        <div style="
            display: flex;
            align-items: flex-start;
            justify-content: space-between;
            overflow-x: auto;
            padding: 16px 0;
        ">
            {"".join(step_items)}
        </div>
        
        <div style="
            margin-top: 16px;
            background: var(--background);
            border-radius: var(--radius-full);
            height: 8px;
            overflow: hidden;
        ">
            <div style="
                background: linear-gradient(90deg, var(--primary), var(--success));
                height: 100%;
                width: {progress_percentage}%;
                border-radius: var(--radius-full);
                transition: width var(--duration-slow) var(--ease-out);
            "></div>
        </div>
    </div>
    
    <style>
    @keyframes pulse {{
        0%, 100% {{
            box-shadow: 0 0 0 0 rgba(46, 134, 171, 0.7);
        }}
        50% {{
            box-shadow: 0 0 0 10px rgba(46, 134, 171, 0);
        }}
    }}
    </style>
    """
    return html


def create_mini_map_navigation(tabs, current_tab, visited_tabs=None):
    """
    Create a mini-map navigation for quick tab access.

    Args:
        tabs: List of tuples (tab_name, icon)
        current_tab: Current active tab name
        visited_tabs: Set of visited tab names

    Returns:
        str: HTML for mini-map navigation
    """
    if visited_tabs is None:
        visited_tabs = {current_tab}
    
    nav_items = []
    
    for tab_name, icon in tabs:
        is_current = tab_name == current_tab
        is_visited = tab_name in visited_tabs
        
        # Determine styling
        if is_current:
            bg_color = "var(--primary)"
            text_color = "white"
            border = "2px solid var(--primary)"
            opacity = "1"
        elif is_visited:
            bg_color = "var(--surface)"
            text_color = "var(--text)"
            border = "2px solid var(--success)"
            opacity = "1"
        else:
            bg_color = "var(--surface)"
            text_color = "var(--text-secondary)"
            border = "2px solid var(--background)"
            opacity = "0.6"
        
        nav_items.append(f"""
        <div 
            title="{tab_name}"
            style="
                width: 50px;
                height: 50px;
                background: {bg_color};
                color: {text_color};
                border: {border};
                border-radius: var(--radius-md);
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                cursor: pointer;
                transition: all var(--duration-normal) var(--ease-out);
                opacity: {opacity};
                position: relative;
            "
            onmouseover="
                this.style.transform='scale(1.1)';
                this.style.boxShadow='var(--shadow-lg)';
                this.style.opacity='1';
            "
            onmouseout="
                this.style.transform='scale(1)';
                this.style.boxShadow='var(--shadow-sm)';
                this.style.opacity='{opacity}';
            "
        >
            <span style="font-size: 1.5rem;">{icon}</span>
            <span style="font-size: 0.6rem; margin-top: 2px; font-weight: 600;">
                {tab_name[:3]}
            </span>
            {f'<div style="position: absolute; top: -4px; right: -4px; width: 12px; height: 12px; background: var(--success); border-radius: 50%; border: 2px solid var(--surface);"></div>' if is_visited and not is_current else ''}
        </div>
        """)
    
    html = f"""
    <div style="
        position: fixed;
        right: 24px;
        top: 50%;
        transform: translateY(-50%);
        background: var(--surface);
        border-radius: var(--radius-lg);
        padding: 12px;
        box-shadow: var(--shadow-xl);
        display: flex;
        flex-direction: column;
        gap: 12px;
        z-index: 1000;
        animation: slide-in-right 0.5s ease-out;
    ">
        <div style="
            text-align: center;
            font-size: 0.7rem;
            font-weight: 600;
            color: var(--text-secondary);
            margin-bottom: 4px;
        ">
            QUICK NAV
        </div>
        {"".join(nav_items)}
    </div>
    """
    return html


def create_tab_badge(count, badge_type="primary"):
    """
    Create a notification badge for tabs.

    Args:
        count: Number to display in badge
        badge_type: Type of badge ('primary', 'success', 'warning', 'error')

    Returns:
        str: HTML for tab badge
    """
    colors = {
        "primary": "var(--primary)",
        "success": "var(--success)",
        "warning": "var(--warning)",
        "error": "var(--error)",
    }
    
    bg_color = colors.get(badge_type, colors["primary"])
    
    html = f"""
    <span style="
        display: inline-flex;
        align-items: center;
        justify-content: center;
        min-width: 20px;
        height: 20px;
        padding: 0 6px;
        background: {bg_color};
        color: white;
        border-radius: var(--radius-full);
        font-size: 0.7rem;
        font-weight: 700;
        margin-left: 8px;
        animation: badge-pop 0.3s ease-out;
    ">
        {count}
    </span>
    
    <style>
    @keyframes badge-pop {{
        0% {{
            transform: scale(0);
        }}
        50% {{
            transform: scale(1.2);
        }}
        100% {{
            transform: scale(1);
        }}
    }}
    </style>
    """
    return html


def create_tab_navigation_controls(can_go_back=False, can_go_forward=False, history_info=""):
    """
    Create back/forward navigation controls for tabs.

    Args:
        can_go_back: Whether back navigation is available
        can_go_forward: Whether forward navigation is available
        history_info: Optional history information text

    Returns:
        str: HTML for navigation controls
    """
    back_opacity = "1" if can_go_back else "0.3"
    forward_opacity = "1" if can_go_forward else "0.3"
    back_cursor = "pointer" if can_go_back else "not-allowed"
    forward_cursor = "pointer" if can_go_forward else "not-allowed"
    
    html = f"""
    <div style="
        display: inline-flex;
        gap: 8px;
        align-items: center;
        background: var(--surface);
        padding: 8px 12px;
        border-radius: var(--radius-md);
        box-shadow: var(--shadow-sm);
    ">
        <button
            onclick="window.parent.postMessage({{type: 'streamlit:setComponentValue', value: 'back'}}, '*')"
            style="
                background: var(--primary);
                color: white;
                border: none;
                border-radius: var(--radius-md);
                padding: 8px 12px;
                cursor: {back_cursor};
                opacity: {back_opacity};
                transition: all var(--duration-normal) var(--ease-out);
                font-weight: 600;
            "
            {'disabled' if not can_go_back else ''}
            onmouseover="if(!this.disabled) this.style.transform='translateX(-2px)'"
            onmouseout="if(!this.disabled) this.style.transform='translateX(0)'"
            title="Go back (Alt + ←)"
        >
            ← Back
        </button>
        
        <button
            onclick="window.parent.postMessage({{type: 'streamlit:setComponentValue', value: 'forward'}}, '*')"
            style="
                background: var(--primary);
                color: white;
                border: none;
                border-radius: var(--radius-md);
                padding: 8px 12px;
                cursor: {forward_cursor};
                opacity: {forward_opacity};
                transition: all var(--duration-normal) var(--ease-out);
                font-weight: 600;
            "
            {'disabled' if not can_go_forward else ''}
            onmouseover="if(!this.disabled) this.style.transform='translateX(2px)'"
            onmouseout="if(!this.disabled) this.style.transform='translateX(0)'"
            title="Go forward (Alt + →)"
        >
            Forward →
        </button>
        
        {f'<span style="color: var(--text-secondary); font-size: 0.875rem; margin-left: 8px;">{history_info}</span>' if history_info else ''}
    </div>
    """
    return html


def create_scroll_restoration_script(scroll_position=0):
    """
    Generate JavaScript to restore scroll position.

    Args:
        scroll_position: Scroll position to restore

    Returns:
        str: JavaScript code for scroll restoration
    """
    script = f"""
    <script>
    // Restore scroll position
    window.addEventListener('load', function() {{
        window.scrollTo(0, {scroll_position});
    }});
    
    // Save scroll position on scroll
    let scrollTimeout;
    window.addEventListener('scroll', function() {{
        clearTimeout(scrollTimeout);
        scrollTimeout = setTimeout(function() {{
            const scrollPos = window.pageYOffset || document.documentElement.scrollTop;
            window.parent.postMessage({{
                type: 'streamlit:setComponentValue',
                value: {{action: 'saveScroll', position: scrollPos}}
            }}, '*');
        }}, 100);
    }});
    </script>
    """
    return script


def create_keyboard_shortcuts_modal():
    """
    Create a modal showing keyboard shortcuts.

    Returns:
        str: HTML for keyboard shortcuts modal
    """
    shortcuts = [
        ("Ctrl + 1-6", "Navigate to specific tab"),
        ("Ctrl + Tab", "Next tab"),
        ("Ctrl + Shift + Tab", "Previous tab"),
        ("Alt + ←", "Go back in history"),
        ("Alt + →", "Go forward in history"),
        ("?", "Show this help"),
        ("Esc", "Close modal"),
    ]
    
    shortcuts_html = ""
    for key, description in shortcuts:
        shortcuts_html += f"""
        <div style="
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 12px;
            border-bottom: 1px solid var(--background);
        ">
            <span style="
                font-family: var(--font-code);
                background: var(--background);
                padding: 4px 8px;
                border-radius: var(--radius-sm);
                font-size: 0.875rem;
                font-weight: 600;
                color: var(--primary);
            ">{key}</span>
            <span style="
                color: var(--text);
                font-size: 0.875rem;
            ">{description}</span>
        </div>
        """
    
    html = f"""
    <div id="keyboard_shortcuts_modal" style="
        display: none;
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: rgba(0, 0, 0, 0.5);
        backdrop-filter: blur(4px);
        z-index: 10000;
        animation: modal-fade-in 0.3s ease-out;
    " onclick="if(event.target.id === 'keyboard_shortcuts_modal') this.style.display='none'">
        <div style="
            position: relative;
            background: var(--surface);
            border-radius: var(--radius-lg);
            box-shadow: var(--shadow-xl);
            max-width: 600px;
            width: 90%;
            margin: 5% auto;
            padding: var(--space-2xl);
            animation: modal-slide-up 0.3s ease-out;
        " onclick="event.stopPropagation()">
            <button 
                onclick="document.getElementById('keyboard_shortcuts_modal').style.display='none'"
                style="
                    position: absolute;
                    top: 16px;
                    right: 16px;
                    background: none;
                    border: none;
                    font-size: 1.5rem;
                    cursor: pointer;
                    color: var(--text-secondary);
                    transition: color var(--duration-fast) var(--ease-out);
                    padding: 4px 8px;
                "
                onmouseover="this.style.color='var(--error)'"
                onmouseout="this.style.color='var(--text-secondary)'"
            >×</button>
            
            <h2 style="
                margin: 0 0 24px 0;
                color: var(--text);
                font-size: 1.5rem;
                display: flex;
                align-items: center;
                gap: 12px;
            ">
                <span style="font-size: 2rem;">⌨️</span>
                Keyboard Shortcuts
            </h2>
            
            <div style="
                color: var(--text);
                line-height: 1.6;
            ">
                {shortcuts_html}
            </div>
            
            <div style="
                margin-top: 24px;
                padding: 16px;
                background: var(--background);
                border-radius: var(--radius-md);
                color: var(--text-secondary);
                font-size: 0.875rem;
            ">
                💡 <strong>Tip:</strong> Press <kbd>?</kbd> anytime to show this help
            </div>
        </div>
    </div>
    """
    return html


def create_keyboard_navigation_script(tab_names):
    """
    Generate JavaScript for keyboard navigation.

    Args:
        tab_names: List of tab names

    Returns:
        str: JavaScript code for keyboard shortcuts
    """
    tab_names_js = str(tab_names).replace("'", '"')
    
    script = f"""
    <script>
    // Keyboard navigation
    const tabNames = {tab_names_js};
    
    document.addEventListener('keydown', function(e) {{
        // Show keyboard shortcuts modal with '?'
        if (e.key === '?' && !e.ctrlKey && !e.altKey && !e.shiftKey) {{
            e.preventDefault();
            const modal = document.getElementById('keyboard_shortcuts_modal');
            if (modal) {{
                modal.style.display = 'block';
            }}
            return;
        }}
        
        // Close modal with Escape
        if (e.key === 'Escape') {{
            const modal = document.getElementById('keyboard_shortcuts_modal');
            if (modal && modal.style.display === 'block') {{
                modal.style.display = 'none';
                e.preventDefault();
                return;
            }}
        }}
        
        // Ctrl + 1-6 for direct tab navigation
        if (e.ctrlKey && !e.shiftKey && !e.altKey) {{
            const num = parseInt(e.key);
            if (num >= 1 && num <= 6 && num <= tabNames.length) {{
                e.preventDefault();
                window.parent.postMessage({{
                    type: 'streamlit:setComponentValue',
                    value: {{action: 'navigateToTab', tab: tabNames[num - 1]}}
                }}, '*');
            }}
        }}
        
        // Ctrl + Tab for next tab
        if (e.ctrlKey && e.key === 'Tab' && !e.shiftKey) {{
            e.preventDefault();
            window.parent.postMessage({{
                type: 'streamlit:setComponentValue',
                value: {{action: 'nextTab'}}
            }}, '*');
        }}
        
        // Ctrl + Shift + Tab for previous tab
        if (e.ctrlKey && e.key === 'Tab' && e.shiftKey) {{
            e.preventDefault();
            window.parent.postMessage({{
                type: 'streamlit:setComponentValue',
                value: {{action: 'previousTab'}}
            }}, '*');
        }}
        
        // Alt + Left Arrow for back
        if (e.altKey && e.key === 'ArrowLeft') {{
            e.preventDefault();
            window.parent.postMessage({{
                type: 'streamlit:setComponentValue',
                value: {{action: 'navigateBack'}}
            }}, '*');
        }}
        
        // Alt + Right Arrow for forward
        if (e.altKey && e.key === 'ArrowRight') {{
            e.preventDefault();
            window.parent.postMessage({{
                type: 'streamlit:setComponentValue',
                value: {{action: 'navigateForward'}}
            }}, '*');
        }}
    }});
    
    // Focus management - trap focus in modal
    document.addEventListener('keydown', function(e) {{
        const modal = document.getElementById('keyboard_shortcuts_modal');
        if (modal && modal.style.display === 'block' && e.key === 'Tab') {{
            const focusableElements = modal.querySelectorAll('button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])');
            const firstElement = focusableElements[0];
            const lastElement = focusableElements[focusableElements.length - 1];
            
            if (e.shiftKey && document.activeElement === firstElement) {{
                e.preventDefault();
                lastElement.focus();
            }} else if (!e.shiftKey && document.activeElement === lastElement) {{
                e.preventDefault();
                firstElement.focus();
            }}
        }}
    }});
    </script>
    """
    return script


def create_skip_navigation_links():
    """
    Create skip navigation links for accessibility.

    Returns:
        str: HTML for skip navigation links
    """
    html = """
    <div class="skip-navigation" style="
        position: absolute;
        top: -100px;
        left: 0;
        background: var(--primary);
        color: white;
        padding: 8px 16px;
        border-radius: var(--radius-md);
        z-index: 10001;
        transition: top var(--duration-fast) var(--ease-out);
    ">
        <a href="#main-content" style="
            color: white;
            text-decoration: none;
            font-weight: 600;
        " onfocus="this.parentElement.style.top='10px'" onblur="this.parentElement.style.top='-100px'">
            Skip to main content
        </a>
    </div>
    
    <style>
    .skip-navigation:focus-within {
        top: 10px;
    }
    </style>
    """
    return html


def add_aria_labels_to_tabs():
    """
    Generate ARIA labels for tab navigation.

    Returns:
        str: HTML with ARIA attributes
    """
    html = """
    <script>
    // Add ARIA labels to tabs
    document.addEventListener('DOMContentLoaded', function() {
        // Find all tab buttons
        const tabs = document.querySelectorAll('[data-baseweb="tab"]');
        tabs.forEach((tab, index) => {
            tab.setAttribute('role', 'tab');
            tab.setAttribute('aria-label', `Tab ${index + 1}`);
            tab.setAttribute('aria-selected', tab.classList.contains('active') ? 'true' : 'false');
        });
        
        // Add role to tab list
        const tabList = document.querySelector('[data-baseweb="tab-list"]');
        if (tabList) {
            tabList.setAttribute('role', 'tablist');
            tabList.setAttribute('aria-label', 'Main navigation tabs');
        }
        
        // Add role to tab panels
        const tabPanels = document.querySelectorAll('[data-baseweb="tab-panel"]');
        tabPanels.forEach((panel, index) => {
            panel.setAttribute('role', 'tabpanel');
            panel.setAttribute('aria-labelledby', `tab-${index}`);
        });
    });
    </script>
    """
    return html
