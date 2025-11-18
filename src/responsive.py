"""Responsive design utilities for the dashboard."""


def create_mobile_backdrop():
    """
    Create a backdrop overlay for mobile sidebar.

    Returns:
        str: HTML for mobile backdrop
    """
    html = """
    <div id="mobile-sidebar-backdrop" style="
        display: none;
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: rgba(0, 0, 0, 0.5);
        backdrop-filter: blur(2px);
        z-index: 998;
        animation: fade-in 0.3s ease-out;
    " onclick="this.style.display='none'"></div>
    
    <script>
    // Show backdrop when sidebar is open on mobile
    function updateBackdrop() {
        const sidebar = document.querySelector('[data-testid="stSidebar"]');
        const backdrop = document.getElementById('mobile-sidebar-backdrop');
        
        if (window.innerWidth <= 768 && sidebar && backdrop) {
            const isExpanded = sidebar.getAttribute('aria-expanded') === 'true';
            backdrop.style.display = isExpanded ? 'block' : 'none';
        }
    }
    
    // Listen for sidebar state changes
    const observer = new MutationObserver(updateBackdrop);
    const sidebar = document.querySelector('[data-testid="stSidebar"]');
    if (sidebar) {
        observer.observe(sidebar, { attributes: true, attributeFilter: ['aria-expanded'] });
    }
    
    // Update on resize
    window.addEventListener('resize', updateBackdrop);
    </script>
    """
    return html



def create_responsive_styles():
    """
    Create responsive CSS styles for the dashboard.

    Returns:
        str: CSS for responsive design
    """
    css = """
    <style>
    /* Responsive breakpoints */
    :root {
        --mobile-breakpoint: 768px;
        --tablet-breakpoint: 1024px;
    }
    
    /* Mobile styles */
    @media (max-width: 768px) {
        /* Adjust main content padding */
        .main .block-container {
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }
        
        /* Stack columns vertically */
        [data-testid="column"] {
            width: 100% !important;
            min-width: 100% !important;
        }
        
        /* Adjust font sizes */
        h1 { font-size: 1.75rem !important; }
        h2 { font-size: 1.5rem !important; }
        h3 { font-size: 1.25rem !important; }
        
        /* Hide mini-map on mobile */
        .mini-map-navigation {
            display: none !important;
        }
        
        /* Adjust progress stepper */
        .progress-stepper {
            overflow-x: auto;
            -webkit-overflow-scrolling: touch;
        }
    }
    
    /* Tablet styles */
    @media (min-width: 769px) and (max-width: 1024px) {
        .main .block-container {
            padding-left: 2rem !important;
            padding-right: 2rem !important;
        }
        
        /* Adjust column widths */
        [data-testid="column"] {
            min-width: 45% !important;
        }
    }
    
    /* Desktop styles */
    @media (min-width: 1025px) {
        .main .block-container {
            max-width: 1400px;
            margin: 0 auto;
        }
    }
    
    /* Touch-friendly buttons on mobile */
    @media (hover: none) and (pointer: coarse) {
        button, a {
            min-height: 44px;
            min-width: 44px;
        }
    }
    </style>
    """
    return css
